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
"""

import warnings

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# transformers 4.44 prints a harmless FutureWarning about a setting that only
# changes in later versions. Hide it so it doesn't clutter the app's output.
warnings.filterwarnings("ignore", message=".*clean_up_tokenization_spaces.*")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_model = None  # loaded once, on first use (loading takes a few seconds)


def get_model():
    global _model
    if _model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _model = SentenceTransformer(MODEL_NAME, device=device)
    return _model


def embed_texts(texts, batch_size=32):
    """
    List of strings  ->  2-D numpy array of shape (len(texts), 384).
    Row i is the embedding of texts[i].

    normalize_embeddings=True scales every vector to length 1. Then the
    similarity of two vectors is just their dot product (see cosine_similarity).
    """
    model = get_model()
    vectors = model.encode(
        texts,
        batch_size=batch_size,            # embed 32 texts at a time (faster on GPU)
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=len(texts) > 100,
    )
    return vectors.astype(np.float32)


def embed_query(text):
    """One string -> one vector of shape (384,)."""
    return embed_texts([text])[0]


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
