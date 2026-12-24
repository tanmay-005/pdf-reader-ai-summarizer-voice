"""
STEP 4 of the RAG pipeline: RETRIEVAL
=====================================

Goal: given a question, find the k chunks whose MEANING is closest to it.

    "Which planet is the hottest?"
            |
            v  embed (same model as Step 3!)
       question vector (384 numbers)
            |
            v  compare with EVERY stored chunk vector  ->  one score per chunk
       [0.21, 0.08, 0.55, 0.12, ...]
            |
            v  sort, keep the top k
       best chunks + their sources  --->  (Step 5 gives these to the LLM)

This is the "R" in RAG: Retrieval.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from rag import config
from rag.embeddings import embed_query
from rag.query_rewriter import rewrite_enabled, rewrite_query
from rag.reranker import RERANK_CANDIDATES, rerank, rerank_enabled
from rag.vector_store import sync_index


@dataclass
class SearchResult:
    text: str
    metadata: dict
    score: float  # cosine similarity: higher = closer in meaning
    rerank_score: float | None = None   # Phase 4.3: the cross-encoder's score (None if not reranked)
    weak: bool = False    # cosine below min_score; kept only if the reranker rescues it


# Long-document fix (2026-12-21): a chunk whose cosine score is below MIN_SCORE
# stays a CANDIDATE when the reranker is on, and is kept if the cross-encoder
# gives it at least this score (its logits: about -11 unrelated, +1 or more a
# good match). Noise in long documents (page headers, split words, figure
# labels) pulls the cosine of a good chunk under 0.3; the cross-encoder reads
# the question and the chunk together and still sees the answer.
# Measured on the long set (182 questions, file mode) and the short set:
#   no rescue 76.4%   +2: 78.6%   0 and -2: 79.1%   -5: 81.3%   -8: 81.3%   no limit: 81.9%
#   short set 98.1% for every value. -8 and "no limit" lose the out-of-scope
#   questions that get NO chunk (2/26 -> 1/26 -> 0/26), so -5.
RESCUE_SCORE = -5.0


def search(store, question, k=3, min_score=0.0, sources=None):
    """
    Return the k most similar chunks to `question`, best first.
    Chunks scoring below `min_score` are dropped, so a question about
    something not in your documents can return fewer than k (or zero) results.
    sources (Phase 4.5): search only chunks from these files (stored "source"
    values, from resolve_files); None = all files.
    """
    if len(store) == 0 or sources == []:
        return []

    # 1. Phase 4.4: an LLM adds up to 3 search queries in the words a document
    #    would probably use ("India" -> "Indian Space Research Organisation").
    queries = [question]
    if rewrite_enabled():
        queries += rewrite_query(question)

    # 2. Search once per query. Each: turn it into a vector with the SAME model
    #    used for the chunks, and ask the store for the best chunks. HOW the
    #    store finds them depends on the backend: numpy scores every chunk with
    #    one matrix multiplication; ChromaDB walks its HNSW index (Phase 4.1);
    #    Qdrant also uses the query's exact WORDS (hybrid search, Phase 4.2).
    #    With reranking (Phase 4.3) we take more CANDIDATES (30) than we need.
    reranking = rerank_enabled()
    n = max(k, RERANK_CANDIDATES) if reranking else k
    best = {}            # one entry per chunk, even if several queries found it
    for query in queries:
        hits = store.search_vector(embed_query(query), min(n, len(store)), query_text=query, sources=sources)
        for rank, (text, metadata, score, keyword_match) in enumerate(hits):
            key = (text, json.dumps(metadata, sort_keys=True, default=str))
            # 3. Drop weak matches (score = cosine similarity to the query that
            #    found it). Not "stop at the first weak one": in hybrid search the
            #    order comes from fusion, so a weak chunk can sit above a stronger one.
            #    Phase 4.2b: keep a DISTINCTIVE keyword match even below min_score
            #    (the question has a rare word only this chunk contains).
            #    With reranking, a weak chunk is NOT dropped here: it waits for the
            #    cross-encoder (RESCUE_SCORE, below).
            weak = score < min_score and not keyword_match
            if weak and not reranking:
                continue
            # Keep the chunk's best score, and its best (rank, query number)
            # for the order without reranking: the question's own list first.
            order = (rank, queries.index(query))
            if key not in best:
                best[key] = [SearchResult(text=text, metadata=metadata, score=score, weak=weak), order]
            else:
                best[key][0].score = max(best[key][0].score, score)
                best[key][0].weak = best[key][0].weak and weak    # strong for one query = strong
                best[key][1] = min(best[key][1], order)
    results = [r for r, _ in sorted(best.values(), key=lambda pair: pair[1])]
    if not reranking:
        return results[:k]

    # 4. Phase 4.3: the cross-encoder reads (ORIGINAL question, chunk) together
    #    and re-sorts all the candidates. A weak chunk stays only if the
    #    cross-encoder is sure of it; then keep the best k.
    ranked = rerank(question, results, len(results))
    return [r for r in ranked if not r.weak or r.rerank_score >= RESCUE_SCORE][:k]


def load_or_build_store(data_folder=None, db_folder=None, verbose=True, backend=None):
    """
    Load the index, first syncing it with the files in data/ (Phase 2.4):
    new and changed files are indexed, deleted ones removed, unchanged ones
    cost only a quick fingerprint check. No more deleting vector_db/ by hand.
    backend: "qdrant", "chroma" or "numpy" (default: RAG_VECTOR_DB, else qdrant).
    """
    store, report = sync_index(data_folder, db_folder, backend=backend)
    if verbose and not report.nothing_changed:
        print(report)
    return store


# Where inside a file a chunk came from, from biggest to smallest unit.
# A source can have several: an Excel row is "sheet Moons, row 4".
LOCATION_KEYS = ("sheet", "section", "slide", "page", "table", "row", "record")


def list_files(store):
    """Phase 4.5: {stored source: file type} for every file in the store,
    e.g. {'data\\space_report.pdf': 'pdf', 'data\\sun.html': 'html', ...}."""
    return {m["source"]: m.get("type", "") for m in store.all_metadata()}


def resolve_files(files, names):
    """
    Phase 4.5: turn what the user typed into stored sources to filter on.
        'space_report.pdf'  -> that file (by name, any case)
        'pdf' or '.pdf'     -> every file of that type or extension
        'image'             -> every file of that type (png, jpg ...)
    `files` is list_files(store). Returns (sorted sources, names that matched nothing).
    """
    chosen, unknown = set(), []
    for name in names:
        wanted = name.lower().lstrip(".")
        found = {s for s, kind in files.items()
                 if wanted in (Path(s).name.lower(), kind, Path(s).suffix.lower().lstrip("."))}
        chosen |= found
        if not found:
            unknown.append(name)
    return sorted(chosen), unknown


def files_named_in(question, files):
    """Phase 4.5: files whose full name is written in the question,
    e.g. 'What does space_report.pdf say about Kepler?' -> ['data\\space_report.pdf']."""
    q = question.lower()
    return sorted(s for s in files if Path(s).name.lower() in q)


def format_source(metadata):
    """
    {'source': 'data\\planets.csv', 'row': 4}                 ->  'planets.csv, row 4'
    {'source': 'data\\space_data.xlsx', 'sheet': 'Moons', 'row': 4}
                                                             ->  'space_data.xlsx, sheet Moons, row 4'
    {'source': 'data\\sun.html', 'title': 'The Sun'}         ->  'sun.html'
    """
    parts = [Path(metadata["source"]).name]
    parts += [f"{key} {metadata[key]}" for key in LOCATION_KEYS if key in metadata]
    return ", ".join(parts)


if __name__ == "__main__":
    # Try it:  python -m rag.retriever
    store = load_or_build_store()
    print(f"Searching {len(store)} chunks\n")

    questions = [
        "Which planet is the hottest?",              # answer is in the text file
        "How many moons does Mars have?",            # answer is a CSV row
        "What did India send to the Moon?",          # answer is a JSON record (says ISRO, not India!)
        "Which planet has the most moons?",          # needs COMPARING rows -> watch what happens
        "What is the capital of France?",            # not in our data at all
    ]

    for q in questions:
        print(f'Q: "{q}"')
        for r in search(store, q, k=3):
            preview = r.text.replace("\n", " | ")[:90]
            print(f"   {r.score:.3f}  [{format_source(r.metadata)}]  {preview}")
        print()
