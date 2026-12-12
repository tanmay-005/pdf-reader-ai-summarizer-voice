"""
PHASE 4.1b: THE PRODUCTION-STYLE VECTOR DATABASE, Qdrant
========================================================

Same interface as the numpy store and ChromaStore, so the pipeline doesn't
change. Why Qdrant after Chroma (see the notes, section 16-17):
  - the SAME code runs in three places; only the connection line changes:
        QdrantClient(path="vector_db/qdrant")      local mode: inside our program, a folder
        QdrantClient(url="http://localhost:6333")  a Qdrant server (e.g. in Docker)
        QdrantClient(url="https://...cloud.qdrant.io", api_key=...)   Qdrant Cloud
  - each point can hold SEVERAL vectors (e.g. an embedding + a keyword
    vector), which is how Phase 4.2 hybrid search will work
  - rich filters on the payload (Phase 4.5: "search only in report.pdf")

Words Qdrant uses:
  collection   a table of points (like Chroma's collection)
  point        one row: id + vector + payload
  payload      any JSON we attach to a point: here {"text": ..., "metadata": {...}}

IMPORTANT, measured in Phase 4.1b: LOCAL mode (a folder) is meant for
development. It searches by brute force, like our numpy store. The fast HNSW
index runs in the Qdrant SERVER. Set QDRANT_URL to use a server, e.g.
  docker run -p 6333:6333 qdrant/qdrant      then   $env:QDRANT_URL="http://localhost:6333"
"""

import atexit
import os
import uuid
from pathlib import Path

from rag.embeddings import embed_texts

DIMENSIONS = 384             # all-MiniLM-L6-v2 vectors
BATCH = 256                  # points per upload request

# Local mode allows only ONE client per folder (a second one fails with
# "Storage folder ... is already accessed"), so we share one per folder.
_clients = {}


def collection_name(folder):
    """
    One collection per index folder: vector_db/qdrant -> "vector_db-qdrant",
    vector_db/eval/qdrant -> "vector_db-eval-qdrant". On a SERVER all indexes
    live side by side, so the app's and the evaluation's must not share a name.
    """
    parts = [p for p in Path(folder).parts if p not in ("\\", "/") and not p.endswith(":\\")][-3:]
    return "-".join("".join(c if c.isalnum() or c in "_-" else "_" for c in p) for p in parts)


def get_client(folder):
    from qdrant_client import QdrantClient        # imported only when used
    url = os.environ.get("QDRANT_URL")
    key = url or str(Path(folder).resolve())
    if key not in _clients:
        if url:
            _clients[key] = QdrantClient(url=url, api_key=os.environ.get("QDRANT_API_KEY"))
        else:
            Path(folder).mkdir(parents=True, exist_ok=True)
            _clients[key] = QdrantClient(path=str(folder))
    return _clients[key]


@atexit.register
def close_clients():
    """Close connections while Python is still fully running (closing them
    during shutdown prints an 'Exception ignored ... shutting down' error)."""
    for client in _clients.values():
        client.close()
    _clients.clear()


class QdrantStore:
    """Qdrant backend ("qdrant"): local folder by default, a server if QDRANT_URL is set."""

    def __init__(self, folder):
        from qdrant_client import models
        self.models = models
        self.client = get_client(folder)
        self.name = collection_name(folder)
        if not self.client.collection_exists(self.name):
            self._create()

    def _create(self):
        # COSINE: Qdrant returns the cosine similarity itself as the score
        # (higher = closer), the same number our numpy store computes.
        self.client.create_collection(self.name, vectors_config=self.models.VectorParams(
            size=DIMENSIONS, distance=self.models.Distance.COSINE))

    def __len__(self):
        return self.client.count(self.name, exact=True).count

    def clear(self):
        self.client.delete_collection(self.name)
        self._create()

    def add_documents(self, documents):
        """Embed the chunks and upload them as points: id + vector + payload."""
        if not documents:
            return
        vectors = embed_texts([d.text for d in documents])
        points = [self.models.PointStruct(id=uuid.uuid4().hex, vector=vec.tolist(),
                                          payload={"text": d.text, "metadata": d.metadata})
                  for d, vec in zip(documents, vectors)]
        for i in range(0, len(points), BATCH):
            self.client.upsert(self.name, points=points[i:i + BATCH])

    def keep_only_sources(self, sources):
        """Delete points whose metadata.source is NOT in `sources`; returns how many."""
        m = self.models
        # A filter: "must NOT have metadata.source equal to any of these".
        # (Unlike Chroma, an empty list is fine: then nothing matches, so all are deleted.)
        doomed = m.Filter(must_not=[m.FieldCondition(key="metadata.source",
                                                     match=m.MatchAny(any=sorted(sources)))])
        removed = self.client.count(self.name, count_filter=doomed, exact=True).count
        if removed:
            self.client.delete(self.name, points_selector=m.FilterSelector(filter=doomed))
        return removed

    def search_vector(self, q_vec, k):
        """The k nearest points, best first, as (text, metadata, score)."""
        hits = self.client.query_points(self.name, query=q_vec.tolist(), limit=k,
                                        with_payload=True).points
        return [(h.payload["text"], h.payload["metadata"], h.score) for h in hits]

    def all_metadata(self):
        """Every point's metadata, read page by page ("scroll") so huge collections fit."""
        metadata, offset = [], None
        while True:
            points, offset = self.client.scroll(self.name, limit=1000, offset=offset,
                                                with_payload=["metadata"], with_vectors=False)
            metadata += [p.payload["metadata"] for p in points]
            if offset is None:
                return metadata

    def save(self):
        """Nothing to do: Qdrant stores every upsert/delete straight away."""
