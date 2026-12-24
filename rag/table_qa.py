"""
PHASE 5.1: ASK THE TABLES DIRECTLY (text-to-SQL)
================================================

The problem: "Which planet has the most moons?" fails with search. Every
planet row looks equally similar to the question, so search returns 4 rows
and Jupiter's row may not be one of them. To answer, you must COMPARE all
rows, and search never looks at all rows. (Seen since Step 4.)

The fix: put every table (CSV files, Excel sheets) in a small SQL database,
let the LLM WRITE a query, run the query in code, then let the LLM answer
from the result:

    question --> Gemini writes SQL --> run it on the tables --> rows --> Gemini answers [1]
    "Which planet has      SELECT name, moons, _row         Jupiter, 95, row 5
     the most moons?"      FROM planets ORDER BY moons DESC LIMIT 1

Why SQL and not Python (pandas) code? Running code that an LLM wrote can do
ANYTHING on your computer (delete files, send data). A SQL query can only
read tables, and we add three locks on top:
  1. The database is a COPY in memory, built from the files. The files are
     never opened for writing.
  2. An "authorizer" lets SQLite run only reading actions (SELECT, read a
     column, call a function). INSERT, DROP, ATTACH, PRAGMA ... are refused.
  3. A time limit stops runaway queries, and at most MAX_ROWS rows come back.

Every table has a hidden column _row: the row number we cite (same numbering
as the loaders, so the answer says "planets.csv, row 5" like search does).

Try it:   python -m rag.table_qa "Which planet has the most moons?"
In the app (Phase 5.1): /table Which planet has the most moons?
"""

import csv
import math
import re
import sqlite3
import sys
import time
from pathlib import Path

import openpyxl
from pydantic import BaseModel

from rag import config
from rag.retriever import SearchResult, format_source
from rag.loaders import record_to_text

MAX_ROWS = 50          # rows given to the LLM at most
TIME_LIMIT = 2.0       # seconds a query may run
SAMPLE_ROWS = 3        # example rows per table shown to the LLM


# ----------------------------------------------------------------------------
# 1. Load every table into an in-memory SQLite database
# ----------------------------------------------------------------------------

def sql_name(text):
    """'Distance (km)' -> 'distance_km'. Letters, digits and _ only; never starts with a digit."""
    name = re.sub(r"[^0-9a-zA-Z]+", "_", str(text)).strip("_").lower() or "column"
    return f"t_{name}" if name[0].isdigit() else name


def to_number(value):
    """'95' -> 95, '57.9' -> 57.9, 'gas giant' -> 'gas giant'. Excel numbers stay numbers."""
    if isinstance(value, (int, float)) or value is None:
        return value
    text = str(value).strip()
    if text == "":
        # Long-document fix (2026-12-21): an empty CSV cell is NULL, not ''.
        # In SQLite any text sorts ABOVE every number, so a '' made
        # MAX(pl_bmasse) return '' (exoplanets.csv has 31 empty masses).
        # MAX, MIN, AVG and COUNT(column) all skip NULL.
        return None
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def column_type(values):
    """INTEGER, REAL or TEXT: the narrowest type that fits every non-empty value."""
    values = [v for v in values if v not in (None, "")]
    if values and all(isinstance(v, int) and not isinstance(v, bool) for v in values):
        return "INTEGER"
    if values and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        return "REAL"
    return "TEXT"


def file_kind(metadata):
    """The words a user may say for the file: "the farthest planet in the workbook"."""
    return {".xlsx": "Excel workbook ", ".csv": "CSV file "}.get(Path(metadata["source"]).suffix.lower(), "")


def lost_symbols(name):
    """True if a column name has symbols that its SQL name drops (σ, δ, µ, ‰, º ...)."""
    return any(not (ch.isascii() and (ch.isalnum() or ch in " _-()/,.%")) for ch in name)


def header_position(rows):
    """
    Long-document fix (2026-12-21): which of a sheet's non-empty rows holds the
    column names. Scientific sheets often start with a title or a note:
        row 1   Table S3: Data as plotted in Figure 3 and described in Methods.
        row 4   Sample ID | Depth in core (cm) | Age (ka) | ...      <- header
        row 5   668B 3H-6 92-94 | 2063 | 1384 | ...
    The header is the first row that fills at least half of the table's width
    (a title fills one cell) and holds mostly text (a data row holds numbers).
    Looks at the first 10 rows; if no row fits, the first row is the header.
    """
    filled = lambda r: [c for c in r if c not in (None, "")]
    width = max(len(filled(r)) for r in rows[:20])
    for i, r in enumerate(rows[:10]):
        cells = filled(r)
        texts = [c for c in cells if isinstance(c, str) and not isinstance(to_number(c), (int, float))]
        if len(cells) >= max(2, width / 2) and len(texts) > len(cells) / 2:
            return i
    return 0


def read_tables(data_folder=None, only=None):
    """
    Every table in data/ as (table name, source metadata, column names, rows).
    rows = [(row_number, [values...]), ...], numbered like the loaders:
        CSV:   data rows 1, 2, 3 ...            (planets.csv, row 5)
        Excel: the real sheet row (data from 2)  (space_data.xlsx, sheet Moons, row 5)
    only: a set of file names to use (the evaluation's documents); None = all.
    """
    tables = []
    for path in sorted(Path(data_folder or config.get("RAG_DATA_FOLDER")).rglob("*")):
        if not path.is_file() or (only is not None and path.name not in only):
            continue
        if path.suffix.lower() == ".csv":
            with open(path, newline="", encoding="utf-8") as f:
                lines = list(csv.reader(f))
            if lines:
                rows = [(n, [to_number(v) for v in line]) for n, line in enumerate(lines[1:], start=1)]
                tables.append((sql_name(path.stem), {"source": str(path), "type": "csv"}, lines[0], rows))
        elif path.suffix.lower() == ".xlsx":
            workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
            for sheet in workbook.worksheets:
                numbered = [(n, list(r)) for n, r in enumerate(sheet.iter_rows(values_only=True), start=1)
                            if any(c not in (None, "") for c in r)]
                if numbered:
                    top = header_position([r for _, r in numbered])
                    header = [h if h not in (None, "") else f"column_{i}" for i, h in enumerate(numbered[top][1], 1)]
                    rows = [(n, [to_number(v) for v in r]) for n, r in numbered[top + 1:]]
                    metadata = {"source": str(path), "type": "xlsx", "sheet": sheet.title}
                    # The title and notes above the header tell the LLM what the table is.
                    note = " ".join(str(c) for _, r in numbered[:top] for c in r if c not in (None, ""))
                    if note:
                        metadata["note"] = note
                    tables.append((sql_name(f"{path.stem}_{sheet.title}"), metadata, header, rows))
            workbook.close()
    return tables


PART_MIN_ITEMS = 10    # a table with fewer names is too small to call it a part of another one
PART_SHARE = 0.9       # ... and 90% of its names must be in the bigger table


class TableDB:
    """The tables of data/ in one in-memory SQLite database, plus where each came from."""

    def __init__(self, data_folder=None, only=None):
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.sources = {}    # table name -> metadata of its file (and sheet)
        self.columns = {}    # table name -> [(sql column name, original name, type)]
        self.row_counts = {} # table name -> number of rows
        for name, metadata, header, rows in read_tables(data_folder, only):
            names = []
            for original in header:                        # unique SQL names
                base = candidate = sql_name(original)
                i = 2
                while candidate in names or candidate == "_row":
                    candidate, i = f"{base}_{i}", i + 1
                names.append(candidate)
            width = len(names)
            rows = [(n, (values + [None] * width)[:width]) for n, values in rows]
            types = [column_type([v[i] for _, v in rows]) for i in range(width)]
            columns = ", ".join(f'"{c}" {t}' for c, t in zip(names, types))
            self.conn.execute(f'CREATE TABLE "{name}" (_row INTEGER, {columns})')
            self.conn.executemany(f'INSERT INTO "{name}" VALUES ({", ".join("?" * (width + 1))})',
                                  [(n, *values) for n, values in rows])
            self.sources[name] = metadata
            self.columns[name] = list(zip(names, header, types))
            self.row_counts[name] = len(rows)
        self.parts = self.find_parts()   # table name -> (bigger table, its column, its number of items)
        self.conn.commit()
        # Lock 2: from now on, only reading is allowed (see authorizer below).
        self.conn.set_authorizer(authorizer)

    def __len__(self):
        return len(self.sources)

    def find_parts(self):
        """
        Long-document fix (2026-12-21): which tables are only a PART of a bigger one?
        "Nearest 150 planets" has 150 names, and all of them are also in exoplanets.csv,
        which has 6,488. Gemini often took the small sheet for a question about all
        planets; as a fact in the schema, it does not have to guess.
        """
        items = {}      # (table, column) -> its different text values
        for name, columns in self.columns.items():
            for column, _, kind in columns:
                if kind == "TEXT":
                    rows = self.conn.execute(f'SELECT DISTINCT lower("{column}") FROM "{name}" WHERE "{column}" IS NOT NULL')
                    items[name, column] = {value for (value,) in rows}
        parts = {}
        for (name, column), values in items.items():
            # one row per item (a list of planets, not a "method" column), and long enough to mean something
            if len(values) < PART_MIN_ITEMS or len(values) < 0.9 * self.row_counts[name]:
                continue
            for (other, other_column), others in items.items():
                if (other != name and len(others) >= 2 * len(values)
                        and len(values & others) >= PART_SHARE * len(values)
                        and len(others) > parts.get(name, ("", "", 0))[2]):
                    parts[name] = (other, other_column, len(others))
        return parts

    def value_range(self, table, column, kind):
        """' 1992..2026' for a number column, so the LLM sees what the table covers."""
        if kind == "TEXT":
            return ""
        low, high = self.conn.execute(f'SELECT MIN("{column}"), MAX("{column}") FROM "{table}"').fetchone()
        short = lambda v: f"{v:.6g}" if isinstance(v, float) else v       # 26.385920521379283 -> 26.3859
        return "" if low is None else f" {short(low)}..{short(high)}"

    def schema(self):
        """
        What the LLM sees: every table, its file, its columns, a few rows.
            TABLE planets  (from CSV file planets.csv, 8 rows)
              columns: _row INTEGER, name TEXT, type TEXT, moons INTEGER, ...
              example rows: (1, 'Mercury', 'terrestrial', 0, 57.9) ...
        """
        blocks = []
        for name, columns in self.columns.items():
            example = run_sql(self, f'SELECT * FROM "{name}" LIMIT {SAMPLE_ROWS}')[1]
            # Long-document fix (2026-12-21): show the original name when the SQL
            # name lost symbols ('pCO2 2σ (µatm)' -> pco2_2_atm, 'δ18O (‰)' -> t_18o).
            # Only then, and in [label: ...] form: shown in double quotes for every
            # column, Gemini used "Median radius (Earth radii)" as a column name, and
            # SQLite reads an unknown double-quoted name as a TEXT VALUE (no error, no rows).
            column_text = ", ".join(["_row INTEGER"] + [
                f"{c} {t}" + self.value_range(name, c, t) + (f" [label: {o}]" if lost_symbols(str(o)) else "")
                for c, o, t in columns])
            note = self.sources[name].get("note")
            blocks.append(f"TABLE {name}  (from {file_kind(self.sources[name])}{format_source(self.sources[name])}, {self.row_counts[name]} rows)\n"
                          + (f"  note: {note}\n" if note else "")
                          + (f"  ONLY A PART: table {self.parts[name][0]} has all {self.parts[name][2]} items "
                             f"({self.parts[name][1]})\n" if name in self.parts else "")
                          + f"  columns: {column_text}\n"
                          f"  example rows: {'; '.join(map(str, example))}")
        return "\n\n".join(blocks)


# ----------------------------------------------------------------------------
# 2. Run a query safely
# ----------------------------------------------------------------------------

READ_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
if hasattr(sqlite3, "SQLITE_RECURSIVE"):        # WITH RECURSIVE (still only reads)
    READ_ACTIONS.add(sqlite3.SQLITE_RECURSIVE)


def authorizer(action, arg1, arg2, db_name, trigger):
    """SQLite asks this before EVERY step of a query. Allow reading, refuse everything else."""
    return sqlite3.SQLITE_OK if action in READ_ACTIONS else sqlite3.SQLITE_DENY


class UnsafeQuery(Exception):
    pass


def check_sql(sql):
    """
    Lock 0, before SQLite sees it: one statement that starts with SELECT or WITH.
    (The authorizer is the real lock; this check gives a clearer error.)
    """
    sql = sql.strip().rstrip(";").strip()
    if not re.match(r"(?is)^(select|with)\b", sql):
        raise UnsafeQuery("only SELECT queries are allowed")
    if ";" in re.sub(r"'(?:[^']|'')*'", "", sql):     # a ; outside a string = a second statement
        raise UnsafeQuery("only one statement is allowed")
    return sql


def run_sql(db, sql):
    """
    Run one read-only query. Returns (column names, rows), at most MAX_ROWS rows.
    Raises UnsafeQuery or sqlite3.Error (e.g. a misspelt column) on failure.
    """
    sql = check_sql(sql)
    deadline = time.monotonic() + TIME_LIMIT
    # Lock 3: SQLite calls this every 10,000 steps; returning True stops the query.
    db.conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
    try:
        cursor = db.conn.execute(sql)
        rows = cursor.fetchmany(MAX_ROWS)
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e):
            raise UnsafeQuery(f"query took longer than {TIME_LIMIT} s") from e
        raise
    except sqlite3.DatabaseError as e:
        if "not authorized" in str(e):
            raise UnsafeQuery("query tried to do more than read") from e
        raise
    finally:
        db.conn.set_progress_handler(None, 0)
    return [d[0] for d in cursor.description], rows


# ----------------------------------------------------------------------------
# 3. Gemini writes the SQL
# ----------------------------------------------------------------------------

SQL_RULES = """Rules:
- Only SELECT (or WITH ... SELECT). Use only the tables and columns listed.
- Whenever the result comes from specific rows, also SELECT the _row column of
  those rows (and for a JOIN, each table's _row with an alias like moons_row),
  so the answer can cite them. For a count or average, _row is not needed.
- Also SELECT every column the question compares, filters or sorts on, so
  the answer can show the values (for "most moons", select the moons too).
- For most / least / first / last / largest, keep ties: use
  WHERE col = (SELECT MAX(col) FROM ...) instead of ORDER BY ... LIMIT 1.
- When more than one table could answer, choose in this order:
  1. If the question names a file, a sheet or a kind of file, use only tables from
     it: "workbook", "spreadsheet" or "Excel" = .xlsx, "CSV" = .csv.
  2. A summary table that already has the exact figure asked for.
  3. The table with ALL the items. A table marked ONLY A PART is right only if the
     question asks about that part ("the 150 nearest planets").
- If the question asks WHICH items, use a table that has their names.
- Text matching: use LIKE or lower(...) so case does not matter.
- Return at most 50 rows."""

SQL_INSTRUCTION = """You write ONE SQLite query that answers a question from these tables.
""" + SQL_RULES + """
- First write "plan", one or two short sentences: the file or kind of file the
  question names, if any; the tables that have the columns, and which of them are
  ONLY A PART; and so which one to use.
- If the tables cannot answer the question, set can_answer to false and sql to "".

Tables:
{schema}"""


class SqlReply(BaseModel):
    plan: str = ""       # written FIRST, so the choice of table is thought out before the SQL
    can_answer: bool
    sql: str


def write_sql(db, question, model=None, instruction=SQL_INSTRUCTION):
    """Question -> SqlReply(can_answer, sql). Uses Gemini with structured output.
    instruction: SQL_INSTRUCTION (/table: always try the tables) or, for
    Phase 5.2 routing, rag.router.ROUTE_INSTRUCTION (first decide IF tables fit)."""
    from google.genai import types
    from rag.generator import get_client   # imported here: generator imports retriever
    response = get_client().models.generate_content(
        model=model or config.get("GEMINI_MODEL"),
        contents=f"Question: {question}",
        config=types.GenerateContentConfig(
            system_instruction=instruction.format(schema=db.schema()),
            temperature=0.0,                    # same question -> same query
            response_mime_type="application/json",
            response_schema=SqlReply,
        ),
    )
    return response.parsed or SqlReply(can_answer=False, sql="")


# ----------------------------------------------------------------------------
# 4. Turn the result into "sources" and answer with Step 5's generator
# ----------------------------------------------------------------------------

def tables_in(db, sql):
    """The tables a query names, in order: 'FROM planets JOIN ...' -> ['planets']."""
    words = set(re.findall(r'[A-Za-z_][A-Za-z0-9_]*', sql.lower()))
    return [t for t in db.sources if t in words]


def tidy_number(value):
    """
    1320.8333333333333 -> 1320.83. Only a float with more than 10 significant
    digits is rounded (an AVG, a division, 0.1 + 0.2): nobody types that into a
    file. A value from the file, like 326.843, stays exact. The result keeps at
    least 2 decimals and 6 significant digits, so 0.0033333333333 -> 0.00333333.
    """
    if not isinstance(value, float) or not math.isfinite(value) or value == 0:
        return value
    if float(f"{value:.10g}") == value:
        return value
    return round(value, max(2, 5 - math.floor(math.log10(abs(value)))))


def result_to_sources(db, sql, columns, rows):
    """
    Each result row that has a _row column becomes one numbered source with the
    real file and row, e.g. planets.csv, row 5, so the citation [1] points at
    the row you can open and check. Results without _row (a COUNT, an AVG)
    become one source: the result table plus the query that made it.
    """
    rows = [tuple(map(tidy_number, row)) for row in rows]
    used = tables_in(db, sql)
    row_columns = [i for i, c in enumerate(columns) if c == "_row" or c.endswith("_row")]
    one_row_per_source = rows and len(used) == 1 and "_row" in columns and len(row_columns) == 1
    if one_row_per_source:
        i = columns.index("_row")
        results = []
        for row in rows:
            record = {c: v for c, v in zip(columns, row) if c != "_row"}
            metadata = {**db.sources[used[0]], "row": row[i]}
            # The query goes with every row: "Mercury" alone does not say it is
            # the CLOSEST planet; the ORDER BY / WHERE in the query does.
            text = f"{record_to_text(record)}\n(one of {len(rows)} rows returned by the SQL query: {sql})"
            results.append(SearchResult(text, metadata, score=1.0))
        return results
    table = "\n".join([" | ".join(columns)] + [" | ".join(map(str, r)) for r in rows]) or "(no rows)"
    metadata = dict(db.sources[used[0]]) if used else {"source": "tables"}
    # Phase 7.2: say WHICH file was counted, so "5" reads as "planets.csv has 5
    # rows", not "there are 5 planets" (solar_system.txt names eight).
    files = sorted({Path(db.sources[t]["source"]).name for t in used})
    where = f"computed only from {', '.join(files)}" if files else "computed from the tables"
    return [SearchResult(f"Result of the SQL query ({where}; other documents may say more)\n{sql}\n\n{table}",
                         metadata, score=1.0)]


def ask_tables(db, question, model=None, stream=None):
    """
    The whole of Phase 5.1. Returns (answer, results, sql):
      sql      the query Gemini wrote ("" if the tables can't answer)
      results  the result rows as sources (for the 'Sources:' list)
    stream (Phase 6.3): an AnswerPrinter from pipeline.py, to show the answer
    while it is written (None = return it only).
    """
    from rag.generator import NOT_FOUND_ANSWER, generate_answer
    reply = write_sql(db, question, model)
    if not reply.can_answer or not reply.sql.strip():
        return NOT_FOUND_ANSWER, [], ""
    try:
        columns, rows = run_sql(db, reply.sql)
    except (UnsafeQuery, sqlite3.Error) as e:
        return f"The table query failed ({e}). {NOT_FOUND_ANSWER}", [], reply.sql
    results = result_to_sources(db, reply.sql, columns, rows)
    if stream is None:
        return generate_answer(question, results, model=model), results, reply.sql
    stream.begin(header=f"\nSQL: {reply.sql}")
    answer = generate_answer(question, results, model=model, on_text=stream.feed)
    stream.end(answer)
    return answer, results, reply.sql


if __name__ == "__main__":
    db = TableDB()
    print(f"{len(db)} tables: {', '.join(db.sources)}\n")
    for q in sys.argv[1:] or ["Which planet has the most moons?", "Which planet is closest to the Sun?"]:
        answer, results, sql = ask_tables(db, q)
        print(f"Q: {q}\nSQL: {sql or '(none)'}\nAI: {answer}")
        for n, r in enumerate(results, start=1):
            print(f"  [{n}] {format_source(r.metadata)}")
        print()
