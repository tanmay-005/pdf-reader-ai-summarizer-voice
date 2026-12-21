"""
PHASE 4.3: RERANKING WITH A CROSS-ENCODER
=========================================

Our search compares TWO SEPARATE vectors: one for the question, one for each
chunk. The model makes each vector WITHOUT seeing the other text ("bi-encoder").
That is fast (chunk vectors are made once, at indexing) but not very precise.

A CROSS-ENCODER reads the question and ONE chunk TOGETHER, as one input,
and gives one number: "how well does this chunk answer this question?".
Every word of the question can be compared with every word of the chunk, so
it sees details a vector misses ("Probe-33" vs "Probe-30", "not", "before").
The price: it must run once PER (question, chunk) pair, at question time.
So we use it only on a short list:

    hybrid search -> best 30 candidates -> cross-encoder scores 30 pairs -> best 4

Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (88 MB), trained on MS MARCO,
a large set of real Bing search questions with the passages that answer them.
Its scores are "logits": any number, higher = better (about -11 for an
unrelated chunk, +1 or more for a good match). They are NOT 0-1 similarities.
"""

import os

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_CANDIDATES = 30     # how many search results the reranker re-sorts
# 2026-12-21: 20 -> 30. 20 was chosen when the index had 77 chunks; one long document
# has thousands. Long set, file mode / all files (short set 51 of 52 for every value):
#   20: 152 / 146 of 182    30: 153 / 150    40: 152 / 149    60: 153 / 151, but slower

_model = None


def rerank_enabled():
    """On by default; RAG_RERANK=off switches it off (to compare)."""
    value = os.environ.get("RAG_RERANK", "on").lower()
    if value not in ("on", "off"):
        raise ValueError(f"RAG_RERANK must be 'on' or 'off', not {value!r}")
    return value == "on"


def get_reranker():
    """Load the cross-encoder once (the first call takes a few seconds), on the GPU if there is one."""
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder
        _model = CrossEncoder(RERANK_MODEL)
    return _model


def rerank(question, results, k):
    """
    Re-sort search results by the cross-encoder's score; keep the best k.
    Each result gets .rerank_score; its .score (the cosine similarity used by
    MIN_SCORE) is unchanged.
    """
    if not results:
        return []
    scores = get_reranker().predict([(question, r.text) for r in results])
    for r, s in zip(results, scores):
        r.rerank_score = float(s)
    return sorted(results, key=lambda r: r.rerank_score, reverse=True)[:k]
