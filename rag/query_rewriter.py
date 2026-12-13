"""
PHASE 4.4: QUERY REWRITING
==========================

Users don't write questions in the words their documents use:

    question:   "What did India send to the Moon?"
    document:   "ISRO landed Chandrayaan-3 near the lunar south pole ..."

"India" is not in the document, and the vector for the question is not very
close to the vector for the chunk. Search (Phase 4.2) and reranking (4.3)
can only work with the words they are given.

So BEFORE searching, a small LLM writes 1-3 SEARCH QUERIES in the words a
document would probably use:

    "What did India send to the Moon?"
        -> ["ISRO Moon mission", "Chandrayaan lunar lander", "India lunar mission"]

Then we search with the original question AND each query, merge the
candidates, and the reranker sorts them against the ORIGINAL question
(rag/retriever.py). The rewrites only FIND chunks; they never answer:
the answer still comes only from the chunks (rag/generator.py).

OFF by default (see rewrite_enabled() for the measurements); RAG_REWRITE=on.

Cost: one extra LLM call per question (~0.5-1 s, part of the free-tier
quota). Rewrites are cached in vector_db/query_rewrites.json, so the same
question never costs a second call, and evaluation runs are repeatable.
If the LLM call fails (no internet, quota used up), we search with the
original question only: rewriting may make search better, never break it.
"""

import json
import os
import sys
from pathlib import Path

from pydantic import BaseModel

# Rewriting is a small, easy task: use the fast, cheap model (a different
# free-tier quota from the answering model). Change with GEMINI_REWRITE_MODEL.
DEFAULT_REWRITE_MODEL = "gemini-3.5-flash-lite"
MAX_QUERIES = 3
CACHE_FILE = Path("vector_db") / "query_rewrites.json"
PROMPT_VERSION = 1      # change when the instruction changes, so old cached rewrites aren't reused

REWRITE_INSTRUCTION = f"""You turn a user's question into search queries for a document search engine.
The engine finds passages by meaning AND by exact words.

Write 1 to {MAX_QUERIES} short search queries that would find the passages that answer the question:
- Use the words a document would probably use: official names of organisations,
  missions, places and objects (for example a country's space agency), and both
  the short and the full form of abbreviations ("ISS", "International Space Station").
- Keep IDs, codes, numbers and names EXACTLY as written ("Probe-33", "MAG-3490").
- Each query must look for the SAME thing as the question, in different words.
- Do not answer the question.
- If the question is already clear and specific, one query is enough."""


class Rewrites(BaseModel):
    """The LLM must reply in exactly this shape (structured output, as in Phase 1.3)."""
    queries: list[str]


def rewrite_enabled():
    """
    OFF by default; RAG_REWRITE=on switches it on. Measured on our 46 questions
    (Phase 4.4): with the reranker on, rewriting changed NO rank (98% / MRR
    0.92 both ways), because our 77 chunks are so few that the 20 candidates
    already hold every useful chunk, and the reranker orders them by the
    original question. It cost +1.3 s and one more LLM call per new question.
    Without the reranker it helped (95% / 0.93 -> 98% / 0.94). Switch it on for
    a large collection, where the right chunk can be missing from the candidates.
    """
    value = os.environ.get("RAG_REWRITE", "off").lower()
    if value not in ("on", "off"):
        raise ValueError(f"RAG_REWRITE must be 'on' or 'off', not {value!r}")
    return value == "on"


def rewrite_model():
    return os.getenv("GEMINI_REWRITE_MODEL", DEFAULT_REWRITE_MODEL)


_cache = None
_warned = False
failures = 0            # LLM calls that failed in this run (the evaluation reports it)


def _load_cache():
    global _cache
    if _cache is None:
        try:
            _cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            _cache = {}
    return _cache


def _save_cache():
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_FILE.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(_cache, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, CACHE_FILE)      # atomic, like the index manifest (Phase 2.4)


def clean_queries(question, queries):
    """Drop empty queries and repeats of the question; keep at most MAX_QUERIES."""
    seen = {question.strip().lower()}
    out = []
    for q in queries:
        q = q.strip()
        if q and q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)
    return out[:MAX_QUERIES]


def rewrite_query(question):
    """
    Return up to MAX_QUERIES extra search queries for `question` (not including
    the question itself). Returns [] if the LLM can't be reached.
    """
    global _warned, failures
    model = rewrite_model()
    key = f"{model}|v{PROMPT_VERSION}|{question.strip()}"
    cache = _load_cache()
    if key in cache:
        return cache[key]

    from google.genai import types
    from rag.generator import get_client     # imported here: generator imports retriever, which imports us
    try:
        response = get_client().models.generate_content(
            model=model,
            contents=f"Question: {question}",
            config=types.GenerateContentConfig(
                system_instruction=REWRITE_INSTRUCTION,
                temperature=0.0,                       # same question -> same queries
                response_mime_type="application/json",
                response_schema=Rewrites,
            ),
        )
        queries = clean_queries(question, response.parsed.queries if response.parsed else [])
    except Exception as e:   # no key, no internet, quota used up, bad reply...
        failures += 1
        if not _warned:
            print(f"[query rewriting skipped: {type(e).__name__}: {str(e)[:120]}]")
            _warned = True
        return []
    cache[key] = queries
    _save_cache()
    return queries


if __name__ == "__main__":
    # python -m rag.query_rewriter "What did India send to the Moon?"
    for q in sys.argv[1:] or ["What did India send to the Moon?",
                              "Which world is Probe-33 going to study?",
                              "Since when have astronauts lived on the ISS without a break?"]:
        print(f"{q}\n  -> {rewrite_query(q)}")
