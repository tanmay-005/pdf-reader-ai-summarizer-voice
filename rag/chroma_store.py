"""
PHASE 4.1a: A REAL VECTOR DATABASE, ChromaDB
============================================

Same job as our numpy VectorStore (rag/vector_store.py), same interface, but
a real database does the storing and searching:

    numpy VectorStore                     ChromaDB
    -----------------                     --------
    vectors.npy + chunks.json             chroma.sqlite3 + an HNSW index folder
    rewrites EVERY file on each save      adds / deletes single rows in place
    search: score ALL N chunks            search: walk an HNSW graph, visiting a
      (exact, slows down as N grows)        small part of it (approximate, stays
                                            fast with millions of chunks)
    delete: rebuild 3 lists with a mask   delete: "where source is not in [...]"

HNSW (Hierarchical Navigable Small World) in one picture: every vector is
linked to a few of its nearest neighbours, in layers like a road map
(motorways on top, local streets at the bottom). A search starts at the top,
keeps stepping to whichever neighbour is closer to the question, and drops a
layer when it can't get closer. It checks a few hundred vectors instead of
all of them. The price: it is APPROXIMATE, it can (rarely) miss the true best
match. For our 40 chunks it finds exactly the same results as numpy.

We still make the embeddings ourselves (same model as always) and give them
to Chroma, so both backends hold identical vectors and can be compared fairly.
"""

import uuid
from pathlib import Path

from rag.embeddings import embed_texts
from rag.vector_store import Hit

COLLECTION = "chunks"


def clean_metadata(metadata):
    """
    Chroma stores metadata values that are str, int, float or bool (no None,
    and the dict can't be empty). Our loaders sometimes write None (e.g. an
    HTML page with no <title>), so those keys are left out. Leaving a key out
    is what format_source already expects ("if key in metadata").
    """
    return {k: v if isinstance(v, (str, int, float, bool)) else str(v)
            for k, v in metadata.items() if v is not None}


class ChromaStore:
    """ChromaDB backend ("chroma"), stored on disk in `folder`."""

    def __init__(self, folder):
        import chromadb                                  # imported only when used
        from chromadb.config import Settings

        Path(folder).mkdir(parents=True, exist_ok=True)
        # PersistentClient = Chroma running INSIDE our program, saving to a
        # folder (no server). Telemetry off: don't send usage data anywhere.
        self.client = chromadb.PersistentClient(
            path=str(folder), settings=Settings(anonymized_telemetry=False))
        self.collection = self._open_collection()

    def _open_collection(self):
        # A "collection" is like a table. embedding_function=None: we give it
        # our own vectors. space "cosine": its distance = 1 - cosine similarity.
        return self.client.get_or_create_collection(
            COLLECTION, embedding_function=None, configuration={"hnsw": {"space": "cosine"}})

    def __len__(self):
        return self.collection.count()

    def clear(self):
        self.client.delete_collection(COLLECTION)
        self.collection = self._open_collection()

    def add_documents(self, documents):
        """Embed the chunks and add them as rows: id + vector + text + metadata."""
        if not documents:
            return
        texts = [d.text for d in documents]
        vectors = embed_texts(texts)
        batch = self.client.get_max_batch_size()           # Chroma's limit per call (~5,000)
        for i in range(0, len(texts), batch):
            self.collection.add(
                ids=[uuid.uuid4().hex for _ in texts[i:i + batch]],   # every row needs a unique id
                embeddings=vectors[i:i + batch],
                documents=texts[i:i + batch],
                metadatas=[clean_metadata(d.metadata) for d in documents[i:i + batch]],
            )

    def keep_only_sources(self, sources):
        """Delete chunks of every file NOT in `sources`; returns how many were deleted."""
        # Chroma refuses "$nin" with an empty list, so "keep nothing" = take every id.
        where = {"source": {"$nin": sorted(sources)}} if sources else None
        ids = self.collection.get(where=where, include=[])["ids"]
        batch = self.client.get_max_batch_size()
        for i in range(0, len(ids), batch):
            self.collection.delete(ids=ids[i:i + batch])
        return len(ids)

    def search_vector(self, q_vec, k, query_text=None, sources=None):
        """
        The k nearest chunks via the HNSW index, best first, as Hits (text, metadata, score).
        query_text is ignored: hybrid search (Phase 4.2) is built on Qdrant only.
        sources (Phase 4.5): only chunks from these files, with Chroma's `where`
        filter (None = every chunk; an empty list = nothing).
        """
        if len(self) == 0 or sources == []:
            return []
        where = None if sources is None else {"source": {"$in": list(sources)}}
        result = self.collection.query(query_embeddings=[q_vec], n_results=k, where=where,
                                       include=["documents", "metadatas", "distances"])
        # One question in -> lists of lists; [0] = the answers for our one question.
        return [Hit(text, meta, 1.0 - dist)         # cosine distance -> similarity score
                for text, meta, dist in zip(result["documents"][0], result["metadatas"][0],
                                            result["distances"][0])]

    def all_metadata(self):
        return self.collection.get(include=["metadatas"])["metadatas"]

    def save(self):
        """Nothing to do: Chroma writes every add/delete to disk straight away."""
