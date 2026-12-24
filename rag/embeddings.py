"""
STEP 3a of the RAG pipeline: EMBEDDINGS
=======================================

Goal: turn text into a list of numbers (a "vector") that captures its MEANING.

    "Mars has a huge volcano"   --->  embedding model  --->  [0.02, -0.11, 0.07, ... 384 numbers]

The magic property: texts with SIMILAR MEANING get SIMILAR NUMBERS, even if
they share no words.

    "Which planet is the hottest?"   ┐  vectors point in almost
    "Venus has the highest temps."   ┘  the same direction  -> similar

    "Which planet is the hottest?"   ┐  vectors point in
    "Voyager 1 launched in 1977."    ┘  different directions -> not similar

This is what lets RAG find the right chunk for a question by meaning,
not just by matching keywords.

Model: all-MiniLM-L6-v2
  - small (~90 MB), fast, runs on your GPU or CPU, free, no API key
  - outputs 384 numbers per text
  - reads at most 256 tokens (~190 words) per text; anything longer is
    silently cut off. That's why Step 2 keeps chunks <= 200 words-ish.

Phase 4.6: the model is switchable, to compare stronger ones:
    $env:RAG_EMBED_MODEL="bge-small"     (PowerShell; default "minilm")
Each model has its own index folder (vector_db/qdrant-bge-small/ ...), so
switching back and forth never rebuilds anything.
Two things change with the model and are kept in EMBED_MODELS:
  - prefixes: BGE models were trained with an instruction in front of the
    QUESTION (not the documents). Leaving it out costs accuracy.
  - min_score: every model has its own score range. MiniLM gives unrelated
    text ~0.0-0.2; BGE gives it ~0.4-0.6. So MIN_SCORE must be set per model.
"""

import threading
import warnings
from typing import NamedTuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from rag import config

# transformers 4.44 prints a harmless FutureWarning about a setting that only
# changes in later versions. Hide it so it doesn't clutter the app's output.
warnings.filterwarnings("ignore", message=".*clean_up_tokenization_spaces.*")


class EmbedModel(NamedTuple):
    name: str               # the Hugging Face model id
    dimensions: int         # numbers per vector
    query_prefix: str       # put in front of every QUESTION before embedding
    min_score: float        # cosine below this = "not about the question" (MIN_SCORE)


BGE_QUERY = "Represent this sentence for searching relevant passages: "

EMBED_MODELS = {
    "minilm":    EmbedModel("sentence-transformers/all-MiniLM-L6-v2", 384, "", 0.3),
    "bge-small": EmbedModel("BAAI/bge-small-en-v1.5", 384, BGE_QUERY, 0.57),  # min_score measured in Phase 4.6
    "bge-base":  EmbedModel("BAAI/bge-base-en-v1.5", 768, BGE_QUERY, 0.42),   # min_score measured in Phase 4.6
}
DEFAULT_EMBED_MODEL = config.SETTINGS["RAG_EMBED_MODEL"].default


def embed_model_key():
    """The model to use: RAG_EMBED_MODEL, else the default."""
    return config.get("RAG_EMBED_MODEL")


MODEL = EMBED_MODELS[embed_model_key()]   # read once, at start
MODEL_NAME = MODEL.name
DIMENSIONS = MODEL.dimensions

# Phase 8.4: questions of several users run at the same time, but the model and
# its tokenizer can do only one thing at a time ("Already borrowed" error).
# RLock: the same thread may take it twice (encode -> get_model).
MODEL_LOCK = threading.RLock()
LOCKED_TEXTS = 128
_model = None  # loaded once, on first use (loading takes a few seconds)


def get_model():
    global _model
    with MODEL_LOCK:
        if _model is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _model = SentenceTransformer(MODEL_NAME, device=device)
        return _model


def embed_texts(texts, batch_size=32):
    """
    List of strings  ->  2-D numpy array of shape (len(texts), DIMENSIONS).
    Use it for DOCUMENTS (chunks); questions go through embed_query.
    Row i is the embedding of texts[i].

    normalize_embeddings=True scales every vector to length 1. Then the
    similarity of two vectors is just their dot product (see cosine_similarity).
    """
    model = get_model()
    parts = []
    for i in range(0, max(len(texts), 1), LOCKED_TEXTS):
        with MODEL_LOCK:                      # Phase 8.5: free it between the parts, so that a question
            parts.append(model.encode(        # of somebody else does not wait for a whole long document
                texts[i:i + LOCKED_TEXTS],
                batch_size=batch_size,        # embed 32 texts at a time (faster on GPU)
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ))
    return np.concatenate(parts).astype(np.float32)


def max_tokens():
    """Phase 3.1: how many tokens the model reads per text (MiniLM: 256).
    Anything after that is cut off ("truncated") and does not affect the vector."""
    return get_model().max_seq_length


def count_tokens(text):
    """Phase 3.1: the number of tokens (word pieces) the model sees in `text`,
    without the 2 special tokens it adds around every text ([CLS], [SEP]).
    "Kestrel" -> ["kest", "##rel"] = 2 tokens; numbers and rare words cost more."""
    model = get_model()
    with MODEL_LOCK:
        return len(model.tokenizer.tokenize(text))


def embed_query(text):
    """One QUESTION -> one vector of shape (DIMENSIONS,). Adds the model's
    query prefix (BGE: "Represent this sentence for searching ...")."""
    return embed_texts([MODEL.query_prefix + text])[0]


def cosine_similarity(a, b):
    """
    How similar are two vectors? Returns a number from -1 to 1:
       ~1   -> same meaning
       ~0   -> unrelated
      <0    -> opposite-ish (rare for text)
    Because our vectors are already length 1, cosine similarity is simply
    the dot product: multiply matching numbers and add them all up.
    """
    return float(np.dot(a, b))


if __name__ == "__main__":
    # Try it:  python -m rag.embeddings
    question = "Which planet is the hottest?"
    candidates = [
        "Venus has surface temperatures around 465 degrees Celsius.",  # same meaning, few shared words
        "Mars has the largest volcano in the Solar System.",           # same topic (planets), different fact
        "Voyager 1 was launched by NASA in 1977.",                     # space, but unrelated
        "I like eating pizza on Fridays.",                             # completely unrelated
    ]

    q_vec = embed_query(question)
    c_vecs = embed_texts(candidates)

    print(f"Each embedding has {q_vec.shape[0]} numbers. First 5 of the question's:")
    print(np.round(q_vec[:5], 3), "\n")

    print(f'Question: "{question}"\n')
    for text, vec in zip(candidates, c_vecs):
        print(f"{cosine_similarity(q_vec, vec):.3f}  {text}")
