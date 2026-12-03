"""
STEP 3b of the RAG pipeline: THE VECTOR STORE (our own mini vector database)
============================================================================

Goal: keep every chunk next to its embedding, and save them to disk so we
only embed our documents ONCE, not every time we ask a question.

    chunks  --->  embed  --->  VectorStore  --->  saved in  vector_db/
                                 |
                                 |  vectors:  N x 384 numpy array (row i = chunk i's embedding)
                                 |  texts:    N chunk texts
                                 |  metadata: N metadata dicts

The three lists are kept "in line": position i in each one belongs to the
same chunk. That alignment is the whole trick: find the best row in
`vectors`, and the same index gives you its text and its source.

We build this from scratch with numpy so you can see what a vector database
really does. Later we'll swap in a real one (Chroma / FAISS / Qdrant), which
does the same job faster and with more features.
"""

import json
from pathlib import Path

import numpy as np

from rag.chunking import chunk_documents
from rag.embeddings import embed_texts
from rag.loaders import load_directory


class VectorStore:
    def __init__(self, dim=384):
        self.vectors = np.zeros((0, dim), dtype=np.float32)  # 0 rows to start
        self.texts = []
        self.metadata = []

    def __len__(self):
        return len(self.texts)

    def add_documents(self, documents):
        """Embed a list of Documents (chunks) and append them to the store."""
        if not documents:
            return
        texts = [doc.text for doc in documents]
        new_vectors = embed_texts(texts)

        self.vectors = np.vstack([self.vectors, new_vectors])  # stack new rows underneath
        self.texts.extend(texts)
        self.metadata.extend(doc.metadata for doc in documents)

    # ---- saving & loading -------------------------------------------------
    # vectors   -> vectors.npy   (numpy's fast binary format)
    # texts+meta -> chunks.json  (human-readable, open it and look!)

    def save(self, folder="vector_db"):
        folder = Path(folder)
        folder.mkdir(exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        records = [{"text": t, "metadata": m} for t, m in zip(self.texts, self.metadata)]
        (folder / "chunks.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder="vector_db"):
        folder = Path(folder)
        store = cls()
        store.vectors = np.load(folder / "vectors.npy")
        records = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        store.texts = [r["text"] for r in records]
        store.metadata = [r["metadata"] for r in records]
        return store


def build_index(data_folder="data", db_folder="vector_db", chunk_size=200, overlap=40):
    """The full indexing pipeline: Step 1 -> Step 2 -> Step 3, saved to disk."""
    documents = load_directory(data_folder)                    # Step 1: load
    chunks = chunk_documents(documents, chunk_size, overlap)   # Step 2: chunk
    store = VectorStore()
    store.add_documents(chunks)                                # Step 3: embed + store
    store.save(db_folder)
    return store


if __name__ == "__main__":
    # Try it:  python -m rag.vector_store
    store = build_index()
    print(f"Indexed {len(store)} chunks -> vector_db/")
    print(f"vectors array shape: {store.vectors.shape}   (rows = chunks, columns = numbers per embedding)\n")

    # Prove that saving + loading gives back exactly the same data.
    loaded = VectorStore.load()
    print("Reloaded from disk:", len(loaded), "chunks,",
          "vectors identical:", np.array_equal(store.vectors, loaded.vectors))
    print("\nChunk 0 metadata:", loaded.metadata[0])
    print("Chunk 0 text:    ", loaded.texts[0].replace("\n", " | "))
    print("Chunk 0 vector:  ", np.round(loaded.vectors[0][:5], 3), "... (384 numbers)")
