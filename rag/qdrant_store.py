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
    vector), which is how Phase 4.2 hybrid search works (below)
  - rich filters on the payload (Phase 4.5: "search only in report.pdf")

PHASE 4.2, HYBRID SEARCH: every point has TWO vectors:
    "dense"     the embedding (384 numbers, meaning)
    "keywords"  a sparse BM25 vector (exact words, IDs, codes; rag/keywords.py)
A search runs both, then MERGES ("fuses") the two lists into one. A chunk
near the top of EITHER list rises; one near the top of BOTH wins. The two
scores are on different scales (cosine 0-1 vs BM25 0-10+), so they can't
simply be added: see fusion_mode() for the two methods (DBSF, RRF).
Set RAG_SEARCH=dense to switch the keyword part off.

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
import uuid
from pathlib import Path

import numpy as np

from rag import config
from rag.embeddings import DIMENSIONS, embed_texts
from rag.keywords import bm25_document_vector, bm25_query_vector
from rag.vector_store import Hit

BATCH = 256                  # points per upload request
DENSE, KEYWORDS = "dense", "keywords"    # the names of the two vectors in every point
PREFETCH = 20
# A keyword match is DISTINCTIVE when the best keyword chunk scores at least
# this many times the second best: the question has a rare word ("MAG-3490",
# "Olympus") that only this chunk contains. Such a chunk is kept even if its
# cosine score is below MIN_SCORE (Phase 4.2b). Measured BM25 scores: real
# ID/name matches 5.7-10.1 with ratio 2.2-5.1; a common word ("Moon") 2.8 vs
# 2.7, ratio 1.0.
DISTINCTIVE_RATIO = 2.0                # candidates taken from EACH list before merging


def search_mode():
    """'hybrid' (default) or 'dense', from the RAG_SEARCH environment variable."""
    return config.get("RAG_SEARCH")


def fusion_mode():
    """
    How the dense and keyword lists are merged, from RAG_FUSION:
      "dbsf" (default)  Distribution-Based Score Fusion: each list's scores are
                        rescaled to the same range (using their mean and spread),
                        then added. HOW MUCH better a chunk scored still counts.
      "rrf"             Reciprocal Rank Fusion: 1/(k + rank) from each list.
                        Only the ORDER counts.
    Measured on our 46 questions (Phase 4.2): DBSF MRR 0.93, RRF 0.89, dense
    only 0.81. With RRF, weak keyword matches pushed some good dense matches
    (paraphrased questions) down one place.
    """
    return config.get("RAG_FUSION")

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
    url = config.get("QDRANT_URL")
    key = url or str(Path(folder).resolve())
    if key not in _clients:
        if url:
            _clients[key] = QdrantClient(url=url, api_key=config.get("QDRANT_API_KEY") or None)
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


def close_client(folder):
    """Phase 8.4: free one local index (its memory, and its files on Windows). A server stays connected."""
    client = _clients.pop(str(Path(folder).resolve()), None)
    if client:
        client.close()


def drop_collection(folder):
    """Phase 8.4: delete an index on a Qdrant SERVER (a local one is deleted with its folder)."""
    get_client(folder).delete_collection(collection_name(folder))


class QdrantStore:
    """Qdrant backend ("qdrant"): local folder by default, a server if QDRANT_URL is set."""

    def __init__(self, folder):
        from qdrant_client import models
        self.models = models
        self.client = get_client(folder)
        self.name = collection_name(folder)
        if not self.client.collection_exists(self.name):
            self._create()
        if config.get("QDRANT_URL"):
            # Phase 4.5: a payload INDEX on the file name, like a database index:
            # the server finds a file's chunks without reading every point.
            # (Local mode has no payload indexes, so only for a server. Creating
            # an index that exists already does nothing.)
            self.client.create_payload_index(self.name, "metadata.source",
                                             field_schema=self.models.PayloadSchemaType.KEYWORD)

    def _create(self):
        # Two NAMED vectors per point. COSINE: Qdrant returns the cosine
        # similarity itself as the dense score. Modifier.IDF: Qdrant multiplies
        # each keyword weight by its IDF (rare words count more), computed over
        # the whole collection, so it stays right as files come and go.
        m = self.models
        self.client.create_collection(
            self.name,
            vectors_config={DENSE: m.VectorParams(size=DIMENSIONS, distance=m.Distance.COSINE)},
            sparse_vectors_config={KEYWORDS: m.SparseVectorParams(modifier=m.Modifier.IDF)})

    def __len__(self):
        return self.client.count(self.name, exact=True).count

    def clear(self):
        self.client.delete_collection(self.name)
        self._create()

    def add_documents(self, documents):
        """Embed the chunks and upload them as points: id + vector + payload."""
        if not documents:
            return
        m = self.models
        vectors = embed_texts([d.text for d in documents])
        points = []
        for d, vec in zip(documents, vectors):
            indices, values = bm25_document_vector(d.text)
            points.append(m.PointStruct(
                id=uuid.uuid4().hex,
                vector={DENSE: vec.tolist(),
                        KEYWORDS: m.SparseVector(indices=indices, values=values)},
                payload={"text": d.text, "metadata": d.metadata}))
        for i in range(0, len(points), BATCH):
            self.client.upsert(self.name, points=points[i:i + BATCH])

    def copy_from(self, other, new_sources):
        """
        Phase 8.4: copy all points of another store, with their vectors, so
        nothing is read or embedded again.
        new_sources: {source in the other store: source here}.
        """
        offset = None
        while True:
            points, offset = other.client.scroll(other.name, limit=BATCH, offset=offset,
                                                 with_payload=True, with_vectors=True)
            self.client.upsert(self.name, points=[self.models.PointStruct(
                id=uuid.uuid4().hex, vector=p.vector,
                payload={**p.payload, "metadata": {**p.payload["metadata"],
                                                   "source": new_sources[p.payload["metadata"]["source"]]}})
                for p in points])
            if offset is None:
                return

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

    def source_filter(self, sources):
        """Phase 4.5: a Qdrant filter "metadata.source is one of these files" (None = no filter)."""
        if sources is None:
            return None
        m = self.models
        return m.Filter(must=[m.FieldCondition(key="metadata.source", match=m.MatchAny(any=list(sources)))])

    def search_vector(self, q_vec, k, query_text=None, sources=None):
        """
        The k best points, best first, as Hits (text, metadata, score, keyword_match).
        sources (Phase 4.5): search only chunks from these files (None = all).
        The filter runs INSIDE the search (dense, keyword and distinctive-match
        queries alike), not after it, so we still get k results from those files.
        With the question text (and RAG_SEARCH not "dense"): HYBRID search,
        the dense and keyword lists fused into one order. Otherwise dense only.

        The score returned is ALWAYS the dense cosine similarity, also in
        hybrid mode: fused scores only rank chunks against each other, so
        MIN_SCORE ("is this chunk about the question at all?") keeps working.
        So in hybrid mode the ORDER comes from fusion and the scores may not
        be sorted.
        """
        m = self.models
        if sources == []:
            return []
        where = self.source_filter(sources)
        if query_text is None or search_mode() == "dense":
            hits = self.client.query_points(self.name, query=q_vec.tolist(), using=DENSE, query_filter=where,
                                            limit=k, with_payload=True).points
            return [Hit(h.payload["text"], h.payload["metadata"], h.score) for h in hits]

        indices, values = bm25_query_vector(query_text)
        prefetch = [m.Prefetch(query=q_vec.tolist(), using=DENSE, filter=where, limit=max(PREFETCH, k))]
        if indices:   # a question with only stopwords has no keywords
            prefetch.append(m.Prefetch(query=m.SparseVector(indices=indices, values=values),
                                       using=KEYWORDS, filter=where, limit=max(PREFETCH, k)))
        fusion = m.Fusion.RRF if fusion_mode() == "rrf" else m.Fusion.DBSF
        hits = self.client.query_points(self.name, prefetch=prefetch,
                                        query=m.FusionQuery(fusion=fusion), limit=k,
                                        with_payload=True, with_vectors=[DENSE]).points
        distinctive = self._distinctive_keyword_match(indices, values, where)
        # Qdrant stores cosine vectors normalized, and q_vec is normalized, so
        # the dot product is the cosine similarity.
        return [Hit(h.payload["text"], h.payload["metadata"],
                    float(np.dot(np.asarray(h.vector[DENSE], dtype=np.float32), q_vec)),
                    keyword_match=(h.id == distinctive))
                for h in hits]

    def _distinctive_keyword_match(self, indices, values, where=None):
        """
        The id of the best keyword chunk if it is a DISTINCTIVE match (at least
        DISTINCTIVE_RATIO times the second best keyword score), else None.

        Why: MIN_SCORE checks the cosine score only. "olympus mons vs everest"
        has cosine 0.27 with the chunk about Olympus Mons, so MIN_SCORE (0.3)
        dropped the chunk that the keyword half had ranked FIRST.
        """
        if not indices:
            return None
        top = self.client.query_points(self.name, query=self.models.SparseVector(indices=indices, values=values),
                                       using=KEYWORDS, query_filter=where, limit=2, with_payload=False).points
        if top and (len(top) == 1 or top[0].score >= DISTINCTIVE_RATIO * top[1].score):
            return top[0].id
        return None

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
