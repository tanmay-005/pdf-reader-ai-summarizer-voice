"""
PHASE 5.2: ROUTING (search or tables?)
======================================

Phase 5.1 added a second way to answer: a SQL query over the CSV/Excel
tables. But YOU had to choose it with /table. Routing lets the app choose:

    question --> router --> "table":  SQL over the tables  (count, compare, sum, average ...)
                       \\-> "search": hybrid search + rerank (explanations, text, PDFs ...)

The router is ONE Gemini call that does two jobs at once: it decides whether
the tables fit the question, and if they do, it writes the SQL. So:
  - a table question costs no extra call (the SQL was needed anyway);
  - a text question costs one extra call (~1 s) before the search.

This is the first building block of an AGENT: the LLM picks a TOOL (search
or SQL) instead of always running the same steps.

PHASE 5.3 adds a third way: "document". Questions about a WHOLE document
("Summarize it", "What is this paper about?", "What does each section say?")
cannot be answered by search: search finds the 4 chunks most SIMILAR to the
question, and "summarize" is similar to nothing. The router recognises them
and names the file the question means (it gets the list of file names), and
rag/documents.py reads the whole file:

    question --> router --> "table":    SQL over the tables
                       |--> "search":   hybrid search + rerank
                       \-> "document": the whole document, in reading order

Because of this, the router is now called for every question (before 5.3 it
was skipped when there were no tables).

Safe defaults: if the router fails (no internet, quota) or the SQL fails,
the app searches, exactly as before Phase 5.2. $env:RAG_ROUTING="off" always searches
(/table still works).
"""

import os
from pathlib import Path

from pydantic import BaseModel

from rag.table_qa import SQL_RULES, tables_in

ROUTE_INSTRUCTION = """You decide how a question about the user's documents is answered.
There are three ways (route):
  "table"    A SQL query over the tables below.
  "search"   A text search over all the documents (text files, PDFs, Word, slides, web
             pages, and these tables too). Search finds a few passages; it cannot count
             or compare rows, and it cannot see a whole document.
  "document" Read one WHOLE document (or a few) from start to end.

Choose "document" when the question is about a document AS A WHOLE, in any words:
  summarize / sum up / give a summary or overview / tl;dr / the gist / the crux,
  what is it about / what is it telling or talking about / what does it say,
  the main point, idea or message / the key points or takeaways,
  explain it in short or simply / an outline / what each section or part is about.
  Also when "it", "this" or "the document" refers to a file and the question asks
  for a summary of it.
Do NOT choose "document" for a question about ONE topic or fact inside a document,
even if it says "summarize" ("What does the paper say about dropout?", "Summarize
what the report says about Mars", "How many heads does the model use?"): use search.
For "document", put in "document" the file name from the file list below that the
question means: written in the question, or clearly described ("the attention paper",
"the space report", "the rovers slides"). Put "" if the question does not say which
file: "this document", "the document", "the file" or "it" alone do not name a file.
Never guess a file from the topic of the question or from the file list.

Choose "table" (write the query in "sql") when the question needs:
  - counting rows, comparing or ranking rows (most, least, largest, first, closest),
    sums, averages, or a list of ALL rows that match a condition,
  and the columns it needs are in the tables below.
Otherwise choose "search" (sql = ""): explanations ("why", "how does"),
descriptions, anything that is not in these columns, and simple look-ups of one
fact, which search finds well.

When you choose the tables, first write "plan", one or two short sentences: the
file or kind of file the question names, if any; the tables that have the columns,
and which of them are ONLY A PART; and so which one to use. Otherwise plan = "". The query must follow these:
""" + SQL_RULES + """

Tables:
{schema}

Files:
{files}"""


class RouteReply(BaseModel):
    route: str       # "table", "search" or "document"
    plan: str = ""   # for "table": which table and why, written BEFORE the query
    sql: str         # the query, for "table"
    document: str    # the file name, for "document" ("" = not clear)


def write_route(tables, question, files, model=None):
    """Phase 5.3: one Gemini call -> RouteReply (structured output)."""
    from google.genai import types
    from rag.generator import DEFAULT_MODEL, get_client   # imported here: generator imports retriever
    names = "\n".join(sorted({Path(f).name for f in files})) or "(no files)"
    response = get_client().models.generate_content(
        model=model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
        contents=f"Question: {question}",
        config=types.GenerateContentConfig(
            system_instruction=ROUTE_INSTRUCTION.format(schema=tables.schema() if len(tables) else "(no tables)",
                                                        files=names),
            temperature=0.0,                    # same question -> same route
            response_mime_type="application/json",
            response_schema=RouteReply,
        ),
    )
    return response.parsed or RouteReply(route="search", sql="", document="")


def routing_enabled():
    return os.environ.get("RAG_ROUTING", "on").lower() != "off"


ROUTER_FAILED = "router failed"

# Phase 7.2 follow-up: a failed router call falls back to search. For a
# whole-document question ("What is this paper about?") or a count ("How many
# planets?") that answer can be less complete, but it looks normal. The user
# gets one plain sentence (no "router", no error names); the server log has
# the details.
ROUTER_FAILED_NOTE = ("The server is busy, so this answer may be shorter or less complete than usual. "
                      "Try again after some time for a full answer.")


def route_note(route, detail):
    """The note for the user when the router failed and search was used, else None."""
    if route == "search" and str(detail).startswith(ROUTER_FAILED):
        return ROUTER_FAILED_NOTE
    return None


def choose_route(tables, question, sources=None, model=None, files=()):
    """
    Returns ("table", sql), ("search", reason) or ("document", file name or "").
    sources: the /only filter (stored sources), or None = all files. A query may
    use only tables from files inside the filter; otherwise the app searches.
    files (Phase 5.3): the stored sources of all indexed files, so the router can
    name the file a whole-document question means.
    """
    if not routing_enabled():
        return "search", "routing off"
    try:
        reply = write_route(tables, question, files, model)
    except Exception as e:                               # no key, no internet, quota ...
        print(f"Router failed: {type(e).__name__}: {e}")   # the full error, for the server log
        return "search", f"{ROUTER_FAILED} ({type(e).__name__})"
    if reply.route == "document":
        return "document", reply.document.strip()
    if reply.route != "table" or not reply.sql.strip():
        return "search", "the tables do not fit"
    if sources is not None and not any(m["source"] in sources for m in tables.sources.values()):
        return "search", "filter has no tables"
    if sources is not None and any(tables.sources[t]["source"] not in sources
                                   for t in tables_in(tables, reply.sql)):
        return "search", "query uses a table outside the filter"
    return "table", reply.sql
