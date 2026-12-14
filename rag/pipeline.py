"""
THE FULL BASIC RAG PIPELINE
===========================

Ties every step together:

  INDEXING (once, saved to vector_db/)        QUERYING (every question)
  Step 1 load    -> rag/loaders.py            Step 4 retrieve -> rag/retriever.py
  Step 2 chunk   -> rag/chunking.py           Step 5 generate -> rag/generator.py
  Step 3 embed   -> rag/embeddings.py
         store   -> rag/vector_store.py

Run it:   python -m rag.pipeline
Then type questions about the files in data/. Type 'exit' to quit.
Each start syncs the index with data/ (Phase 2.4): new and changed files are
indexed, deleted files removed, unchanged files skipped. Nothing to delete by hand.
The index lives in Qdrant (Phase 4.1b). To use ChromaDB or the hand-built numpy
store, run   $env:RAG_VECTOR_DB="chroma"   (or "numpy") first (PowerShell).
Search is hybrid (Phase 4.2), then a cross-encoder re-sorts the best 20
(Phase 4.3); $env:RAG_RERANK="off" switches the reranker off.
$env:RAG_REWRITE="on" lets an LLM add search queries first (Phase 4.4, off by default).
Phase 4.5: /only space_report.pdf (or a type: /only pdf) searches only there;
/all undoes it; a file name written in the question filters that question.
"""

from pathlib import Path

from rag.generator import generate_answer
from rag.retriever import (files_named_in, format_source, list_files, load_or_build_store,
                           resolve_files, search)
from rag.qdrant_store import search_mode
from rag.query_rewriter import rewrite_enabled, rewrite_query
from rag.reranker import rerank_enabled
from rag.vector_store import backend_name

TOP_K = 4         # how many chunks to give the LLM
MIN_SCORE = 0.3   # ignore chunks less similar than this (see Step 4)


def ask(store, question, k=TOP_K, min_score=MIN_SCORE, sources=None):
    """Retrieve, then generate. Returns (answer, results) so callers can show sources.
    sources (Phase 4.5): search only these files (None = all)."""
    results = search(store, question, k=k, min_score=min_score, sources=sources)
    answer = generate_answer(question, results)
    return answer, results


def main():
    print("Loading index...")
    store = load_or_build_store()
    search = search_mode() if backend_name() == "qdrant" else "dense"
    extras = (" + query rewriting" if rewrite_enabled() else "") + (" + reranking" if rerank_enabled() else "")
    print(f"Ready: {len(store)} chunks indexed in {backend_name()} ({search} search{extras}). "
          f"Ask a question (or 'exit').")
    print("Commands: /files (list files), /only <file or type> (search only there), /all (search everything)\n")

    files = list_files(store)   # Phase 4.5: {stored source: type}, for the filters
    only = None                 # the /only filter: a list of stored sources, or None = all files

    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break
        if not question:
            continue

        # Phase 4.5: filter commands.
        if question.lower() == "/files":
            for source, kind in sorted(files.items()):
                print(f"  {Path(source).name:<28} {kind}")
            print()
            continue
        if question.lower() == "/all":
            only = None
            print("Searching all files.\n")
            continue
        if question.lower().startswith("/only"):
            names = question.split()[1:]
            if not names:
                print("Usage: /only space_report.pdf   or   /only pdf   (several are allowed)\n")
                continue
            chosen, unknown = resolve_files(files, names)
            if unknown:
                print(f"No file or type matches {unknown or names}. Type /files to see them.\n")
                continue
            only = chosen
            print(f"Searching only in: {', '.join(Path(s).name for s in only)}  (/all to undo)\n")
            continue

        # A file named in the question ("... in space_report.pdf?") filters this
        # question only; otherwise the /only filter (if any) applies.
        sources = files_named_in(question, files) or only
        if sources:
            print(f"(searching only in: {', '.join(Path(s).name for s in sources)})")

        try:
            answer, results = ask(store, question, sources=sources)
        except Exception as e:  # e.g. no API key, no internet, rate limit hit
            print(f"Error: {e}\n")
            continue

        if rewrite_enabled():   # already cached by search(), so no extra LLM call
            print(f"\nSearch queries: {[question] + rewrite_query(question)}")
        print(f"\nAI: {answer}\n")
        if results:
            print("Sources:")
            for n, r in enumerate(results, start=1):
                rerank = f", rerank {r.rerank_score:.2f}" if r.rerank_score is not None else ""
                print(f"  [{n}] {format_source(r.metadata)}  (score {r.score:.2f}{rerank})")
        print()


if __name__ == "__main__":
    main()
