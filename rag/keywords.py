"""
PHASE 4.2: KEYWORD VECTORS (BM25) FOR HYBRID SEARCH
===================================================

Embeddings ("dense" vectors) capture MEANING, but they blur exact strings:
"Probe-33" and "Probe-34" get almost the same vector. Keyword search does the
opposite: it only matches the exact words, but matches them precisely.
Hybrid search uses both and merges the two ranked lists (rag/qdrant_store.py).

A keyword vector is SPARSE: instead of 384 numbers that are all used, it has
one number per word that is IN the text, at a position given by the word:

    "probe_id: Probe-33 | target: Ceres"
      -> words  probe, id, probe-33, 33, target, ceres
      -> {crc32("probe"): 0.9, crc32("probe-33"): 1.4, crc32("ceres"): 1.4, ...}
                ^ position = a number made from the word     ^ weight

BM25 (the classic search-engine formula, "Best Matching 25") sets the weights:
  - TF  (term frequency): a word that appears more often counts more, but
        with diminishing returns (the 5th "Mars" adds little), k1 controls this
  - length: a match in a SHORT chunk counts more than in a long one, b controls this
  - IDF (inverse document frequency): RARE words count more than common ones
        ("probe-33" is in 1 chunk, "probe" is in 40). Qdrant computes IDF
        itself over the whole collection (Modifier.IDF), so it stays correct
        when files are added or deleted (incremental indexing keeps working).
"""

import re
import zlib

K1 = 1.2                  # BM25 term-frequency saturation (the usual value)
B = 0.75                  # BM25 length normalisation (the usual value)
AVG_CHUNK_WORDS = 20      # measured on our evaluation chunks: 19.7 words on average
# Tested 2026-12-20 (the app's own files average 49 tokens a chunk, the paper 80):
# 20 / 35 / 50 / 80 / 150 through the real app search. Long documents (82
# questions): the same for every value (hit 96%, MRR 0.933-0.934). Short
# files (52 questions): 20 is best (98%, MRR 0.925); every larger value lost
# q16 and q49 (94%). So 20 stays: a larger value helps nothing and hurts the
# short tables and records.

# Very common words carry no meaning for search ("the", "of"...).
STOPWORDS = set("""a an and are as at be by for from has have how in is it its of on or that the
this to was were what when where which who why will with does do did into than then""".split())

# A "word": letters/digits, optionally joined by - _ . so IDs and codes stay
# whole: probe-33, mag-3490, gpt-4.1, 2045
WORD = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")


def tokenize(text):
    """
    "Which instrument does Probe-08 carry?" -> ['instrument', 'probe-08', 'probe', '08', 'carry']
    Compound words are kept whole AND split, so "Probe-08" also matches "probe 08".
    """
    tokens = []
    for word in WORD.findall(text.lower()):
        parts = re.split(r"[-_.]", word)
        for t in [word] + (parts if len(parts) > 1 else []):
            if t in STOPWORDS:
                continue
            # tiny "stemming": moons -> moon (but not "gas" -> "ga", or "class" -> "clas")
            if len(t) > 4 and t.endswith("s") and not t.endswith("ss") and not t[-2].isdigit():
                t = t[:-1]
            tokens.append(t)
    return tokens


def term_id(token):
    """A stable number for a word (its position in the sparse vector). crc32 fits Qdrant's uint32."""
    return zlib.crc32(token.encode("utf-8"))


def bm25_document_vector(text):
    """
    A chunk -> (indices, values): BM25 weights WITHOUT the IDF part (Qdrant adds it).
    weight = tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / AVG_CHUNK_WORDS))
    """
    tokens = tokenize(text)
    counts = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    norm = K1 * (1 - B + B * len(tokens) / AVG_CHUNK_WORDS)
    weights = {}
    for token, tf in counts.items():
        idx = term_id(token)
        weights[idx] = weights.get(idx, 0.0) + tf * (K1 + 1) / (tf + norm)
    return list(weights), list(weights.values())


def bm25_query_vector(text):
    """A question -> (indices, values): weight 1 per distinct word; IDF then ranks rare words higher."""
    ids = sorted({term_id(t) for t in tokenize(text)})
    return ids, [1.0] * len(ids)


if __name__ == "__main__":
    # Try it:  python -m rag.keywords
    for s in ["Which instrument does Probe-08 carry?",
              "probe_id: Probe-33 | target: Ceres | launch_year: 2034 | instrument: MAG-3490",
              "Jupiter has 95 known moons."]:
        print(f"{s!r}\n  tokens: {tokenize(s)}")
        idx, val = bm25_document_vector(s)
        print(f"  BM25 weights: {[round(v, 2) for v in val]}\n")
