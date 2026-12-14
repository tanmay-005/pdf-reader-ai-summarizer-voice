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

Safe defaults: if the router fails (no internet, quota) or the SQL fails,
the app searches, exactly as before Phase 5.2. $env:RAG_ROUTING="off" always searches
(/table still works).
"""

import os

from rag.table_qa import SQL_RULES, SqlReply, tables_in, write_sql

ROUTE_INSTRUCTION = """You decide how a question about the user's documents is answered.
There are two ways:
  1. A SQL query over the tables below.
  2. A text search over all the documents (text files, PDFs, Word, slides, web pages,
     and these tables too). Search finds passages; it cannot count or compare rows.

Choose the tables (can_answer = true, and write the query) when the question needs:
  - counting rows, comparing or ranking rows (most, least, largest, first, closest),
    sums, averages, or a list of ALL rows that match a condition,
  and the columns it needs are in the tables below.
Otherwise choose search (can_answer = false, sql = ""): explanations ("why", "how does"),
descriptions, anything that is not in these columns, and simple look-ups of one
fact, which search finds well.

When you choose the tables, the query must follow these:
""" + SQL_RULES + """

Tables:
{schema}"""


def routing_enabled():
    return os.environ.get("RAG_ROUTING", "on").lower() != "off"


def choose_route(tables, question, sources=None, model=None):
    """
    Returns ("table", sql) or ("search", reason).
    sources: the /only filter (stored sources), or None = all files. A query may
    use only tables from files inside the filter; otherwise the app searches.
    """
    if not routing_enabled():
        return "search", "routing off"
    if len(tables) == 0:
        return "search", "no tables"
    if sources is not None and not any(m["source"] in sources for m in tables.sources.values()):
        return "search", "filter has no tables"         # skip the Gemini call
    try:
        reply = write_sql(tables, question, model, instruction=ROUTE_INSTRUCTION)
    except Exception as e:                               # no key, no internet, quota ...
        return "search", f"router failed ({type(e).__name__})"
    if not reply.can_answer or not reply.sql.strip():
        return "search", "the tables do not fit"
    if sources is not None and any(tables.sources[t]["source"] not in sources
                                   for t in tables_in(tables, reply.sql)):
        return "search", "query uses a table outside the filter"
    return "table", reply.sql
