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
"""

from rag.generator import generate_answer
from rag.retriever import format_source, load_or_build_store, search
from rag.qdrant_store import search_mode
from rag.query_rewriter import rewrite_enabled, rewrite_query
from rag.reranker import rerank_enabled
from rag.vector_store import backend_name

TOP_K = 4         # how many chunks to give the LLM
MIN_SCORE = 0.3   # ignore chunks less similar than this (see Step 4)


def ask(store, question, k=TOP_K, min_score=MIN_SCORE):
    """Retrieve, then generate. Returns (answer, results) so callers can show sources."""
    results = search(store, question, k=k, min_score=min_score)
    answer = generate_answer(question, results)
    return answer, results


def main():
    print("Loading index...")
    store = load_or_build_store()
    search = search_mode() if backend_name() == "qdrant" else "dense"
    extras = (" + query rewriting" if rewrite_enabled() else "") + (" + reranking" if rerank_enabled() else "")
    print(f"Ready: {len(store)} chunks indexed in {backend_name()} ({search} search{extras}). "
          f"Ask a question (or 'exit').\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break
        if not question:
            continue

        try:
            answer, results = ask(store, question)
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
