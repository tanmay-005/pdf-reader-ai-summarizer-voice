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

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rag.embeddings import embed_query
from rag.vector_store import sync_index


@dataclass
class SearchResult:
    text: str
    metadata: dict
    score: float  # cosine similarity: higher = closer in meaning


def search(store, question, k=3, min_score=0.0):
    """
    Return the k most similar chunks to `question`, best first.
    Chunks scoring below `min_score` are dropped, so a question about
    something not in your documents can return fewer than k (or zero) results.
    """
    if len(store) == 0:
        return []

    # 1. Turn the question into a vector with the SAME model used for the chunks.
    q_vec = embed_query(question)                    # shape (384,)

    # 2. Score every chunk at once with one matrix multiplication.
    #    (N x 384) @ (384,)  ->  (N,)   i.e. one dot product per row.
    #    Vectors are normalized, so each dot product IS the cosine similarity.
    scores = store.vectors @ q_vec

    # 3. Indices of the k highest scores, best first.
    #    argsort sorts low -> high, [::-1] flips it to high -> low.
    k = min(k, len(store))
    top_indices = np.argsort(scores)[::-1][:k]

    # 4. Use each index to look up the text and metadata (the "aligned lists"
    #    trick from Step 3) and drop weak matches.
    results = []
    for i in top_indices:
        if scores[i] < min_score:
            break  # sorted best-first, so everything after this is lower too
        results.append(SearchResult(
            text=store.texts[i],
            metadata=store.metadata[i],
            score=float(scores[i]),
        ))
    return results


def load_or_build_store(data_folder="data", db_folder="vector_db", verbose=True):
    """
    Load the index, first syncing it with the files in data/ (Phase 2.4):
    new and changed files are indexed, deleted ones removed, unchanged ones
    cost only a quick fingerprint check. No more deleting vector_db/ by hand.
    """
    store, report = sync_index(data_folder, db_folder)
    if verbose and not report.nothing_changed:
        print(report)
    return store


# Where inside a file a chunk came from, from biggest to smallest unit.
# A source can have several: an Excel row is "sheet Moons, row 4".
LOCATION_KEYS = ("sheet", "section", "slide", "page", "table", "row", "record")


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
