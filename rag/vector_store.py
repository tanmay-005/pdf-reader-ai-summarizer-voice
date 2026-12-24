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

Phase 2.4 (bottom of this file) keeps it up to date INCREMENTALLY: only new or
changed files are processed, and chunks of deleted files are removed.

We built this from scratch with numpy so you can see what a vector database
really does. Phase 4.1 adds REAL vector databases (rag/chroma_store.py,
rag/qdrant_store.py) behind the same interface, so the rest of the pipeline
doesn't care which one is used:

    THE STORE INTERFACE (every backend has these)
      len(store)                    how many chunks
      store.add_documents(chunks)   embed + add
      store.keep_only_sources(set)  delete chunks of all other files -> how many removed
      store.search_vector(q, k, query_text, sources)   k best Hits (text, metadata, score, keyword_match), best first
                                    (query_text: the question's words, used by
                                    Qdrant hybrid search, Phase 4.2; others ignore it)
      store.all_metadata()          metadata of every chunk
      store.clear()                 delete everything
      store.save()                  make sure it's on disk

Pick one with the RAG_VECTOR_DB environment variable: "qdrant" (default),
"chroma" or "numpy". Each keeps its own folder: vector_db/qdrant/, ...
"""

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np

from rag import config, log
from rag.chunking import chunk_documents, chunk_settings
from rag.embeddings import (DEFAULT_EMBED_MODEL, DIMENSIONS, MODEL_NAME, count_tokens, embed_model_key,
                            embed_texts)
from rag.loaders import LOADERS, load_file


class Hit(NamedTuple):
    """One search result from a store (every backend returns these)."""
    text: str
    metadata: dict
    score: float                  # cosine similarity to the query (what MIN_SCORE checks)
    keyword_match: bool = False   # a DISTINCTIVE keyword match (Qdrant hybrid search only):
                                  # the retriever keeps it even below MIN_SCORE


class VectorStore:
    """The hand-built numpy store (backend "numpy")."""

    def __init__(self, folder=None, dim=DIMENSIONS):
        self.folder = Path(folder) if folder else None
        self.dim = dim
        self.clear()
        if self.folder and (self.folder / "vectors.npy").exists():
            self.vectors = np.load(self.folder / "vectors.npy")
            records = json.loads((self.folder / "chunks.json").read_text(encoding="utf-8"))
            self.texts = [r["text"] for r in records]
            self.metadata = [r["metadata"] for r in records]

    def clear(self):
        self.vectors = np.zeros((0, self.dim), dtype=np.float32)  # 0 rows to start
        self.texts = []
        self.metadata = []

    def __len__(self):
        return len(self.texts)

    def all_metadata(self):
        return list(self.metadata)

    def search_vector(self, q_vec, k, query_text=None, sources=None):
        """
        query_text is ignored here: the numpy store has no keyword search (Phase 4.2
        hybrid search is Qdrant only).
        sources (Phase 4.5): search only chunks whose metadata "source" is in this
        list (None = every chunk; an empty list = nothing).
        Score EVERY chunk at once with one matrix multiplication:
        (N x 384) @ (384,) -> (N,), one dot product per row. Vectors are
        normalized, so each dot product IS the cosine similarity.
        This is "exact" (brute-force) search: it looks at all N chunks.
        """
        if len(self) == 0:
            return []
        scores = self.vectors @ q_vec
        if sources is not None:                  # filter: other files can never be returned
            allowed = set(sources)
            keep = np.array([m["source"] in allowed for m in self.metadata])
            scores = np.where(keep, scores, -np.inf)
            k = min(k, int(keep.sum()))
        top = np.argsort(scores)[::-1][:k]       # indices of the k highest, best first
        return [Hit(self.texts[i], self.metadata[i], float(scores[i])) for i in top]

    def add_documents(self, documents):
        """Embed a list of Documents (chunks) and append them to the store."""
        if not documents:
            return
        texts = [doc.text for doc in documents]
        new_vectors = embed_texts(texts)

        self.vectors = np.vstack([self.vectors, new_vectors])  # stack new rows underneath
        self.texts.extend(texts)
        self.metadata.extend(doc.metadata for doc in documents)

    def keep_only_sources(self, sources):
        """
        Delete every chunk whose source file is NOT in `sources` (Phase 2.4).
        The same True/False mask is applied to all three lists, so they stay in line.
        Returns how many chunks were removed.
        """
        keep = [m["source"] in sources for m in self.metadata]
        removed = keep.count(False)
        self.vectors = self.vectors[np.array(keep, dtype=bool)].reshape(-1, self.vectors.shape[1])
        self.texts = [t for t, k in zip(self.texts, keep) if k]
        self.metadata = [m for m, k in zip(self.metadata, keep) if k]
        return removed

    # ---- saving & loading -------------------------------------------------
    # vectors   -> vectors.npy   (numpy's fast binary format)
    # texts+meta -> chunks.json  (human-readable, open it and look!)

    def save(self):
        folder = self.folder
        folder.mkdir(parents=True, exist_ok=True)
        records = [{"text": t, "metadata": m} for t, m in zip(self.texts, self.metadata)]
        # Write to a temporary file, then swap it in: a crash mid-write can
        # never leave a half-written file behind (os.replace is all-or-nothing).
        with open(folder / "vectors.tmp.npy", "wb") as f:
            np.save(f, self.vectors)
        (folder / "chunks.tmp.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        os.replace(folder / "vectors.tmp.npy", folder / "vectors.npy")
        os.replace(folder / "chunks.tmp.json", folder / "chunks.json")

    def is_consistent(self):
        return len(self.vectors) == len(self.texts) == len(self.metadata)


# ---- choosing a backend (Phase 4.1) -----------------------------------------
BACKENDS = config.SETTINGS["RAG_VECTOR_DB"].choices
DEFAULT_BACKEND = config.SETTINGS["RAG_VECTOR_DB"].default     # Phase 4.1b: Qdrant from here on; Chroma and numpy stay switchable


def backend_name(backend=None):
    """The backend to use: the argument, else RAG_VECTOR_DB, else the default."""
    name = (backend or config.get("RAG_VECTOR_DB")).lower()
    if name not in BACKENDS:
        raise ValueError(f"Unknown vector database {name!r}; choose one of {BACKENDS}")
    return name


def index_folder_name(backend):
    """
    The folder (and so the manifest) for this backend. A Qdrant SERVER
    (QDRANT_URL set) gets its own, "qdrant_server": if the local folder and the
    server shared one manifest, switching between them could leave the
    manifest describing the other one's contents.
    Phase 4.6: a model other than the default gets its own folder too
    ("qdrant-bge-small"): vectors of different models cannot be mixed, and
    separate folders mean switching models never forces a rebuild.
    """
    name = "qdrant_server" if backend == "qdrant" and config.get("QDRANT_URL") else backend
    if embed_model_key() != DEFAULT_EMBED_MODEL:
        name += "-" + embed_model_key()
    return name


def open_store(backend, folder):
    """Open (or create) the store of the chosen backend in `folder`."""
    if backend == "chroma":
        from rag.chroma_store import ChromaStore   # imported only when used
        return ChromaStore(folder)
    if backend == "qdrant":
        from rag.qdrant_store import QdrantStore
        return QdrantStore(folder)
    return VectorStore(folder)


# =============================================================================
# PHASE 2.4: INCREMENTAL INDEXING
# Only (re)process files that are new or changed; drop chunks of deleted files.
#
#   vector_db/manifest.json remembers, for every indexed file, a FINGERPRINT
#   of its content (a SHA-256 hash) and how many chunks it produced:
#     {"settings": {...}, "files": {"data\\planets.csv": {"hash": "9f2c...", "chunks": 5}}}
#
#   Each sync compares the files on disk with the manifest:
#     new        on disk, not in the manifest      -> load, chunk, embed
#     changed    hash differs                       -> drop old chunks, re-embed
#     deleted    in the manifest, not on disk       -> drop its chunks
#     unchanged  same hash                          -> keep, no work at all
# =============================================================================

# Bump this when loaders or chunking change the TEXT they produce: file hashes
# can't see code changes, so the version is part of the settings (any settings
# change = rebuild everything).
INDEX_VERSION = 8   # 2 = Phase 4.2: Qdrant points also hold a keyword (BM25) vector
                    # 3 = 2026-12-20: PDF words split by a font change are joined ("28.4", not "28 . 4")
                    # 4 = 2026-12-21: PDF words split at a line end are joined ("computations")
                    # 5 = 2026-12-21: PDF running headers, footers and page numbers are removed
                    # 6 = 2026-12-21: HTML source lists, link boxes and [12] marks are removed
                    # 7 = 2026-12-21: rows of Word tables start with the table's title
                    # 8 = 2026-12-23: the manifest keeps each document's opening (title page)


def file_hash(path):
    """
    SHA-256 fingerprint of a file's bytes, read in 1 MB pieces (big files never
    fill memory). Any change to the content -> a completely different hash.
    Why not the "last modified" time? Copying, syncing (OneDrive!) or just
    re-saving changes the time without changing the content, and the time can
    stay the same when content does change. The content itself never lies.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_files(data_folder, only=None):
    """
    Every supported file in the folder and sub-folders, as path strings.
    only: a set of file names to keep (e.g. the evaluation's fixed documents);
    None = all files.
    """
    return [str(p) for p in sorted(Path(data_folder).rglob("*"))
            if p.is_file() and p.suffix.lower() in LOADERS and (only is None or p.name in only)]


def index_settings(chunk_size, overlap, unit="words", headings=False, paragraphs=False):
    """Everything that changes the chunks or vectors. If any of it changes, rebuild all.
    (Phase 3.1 added the unit, Phase 3.2 headings and paragraphs: an index
    built with other chunk settings is rebuilt once.)"""
    return {"index_version": INDEX_VERSION, "embedding_model": MODEL_NAME,
            "chunk_unit": unit, "chunk_size": chunk_size, "overlap": overlap,
            "chunk_headings": headings, "chunk_paragraphs": paragraphs}


@dataclass
class SyncReport:
    new: list = field(default_factory=list)
    changed: list = field(default_factory=list)
    deleted: list = field(default_factory=list)
    unchanged: int = 0
    chunks_added: int = 0
    chunks_removed: int = 0
    errors: dict = field(default_factory=dict)    # file -> error message (retried next sync)
    rebuild_reason: str = ""
    seconds: float = 0.0
    total_chunks: int = 0

    @property
    def nothing_changed(self):
        return not (self.new or self.changed or self.deleted or self.errors or self.rebuild_reason)

    def __str__(self):
        if self.nothing_changed:
            return f"Index up to date: {self.unchanged} files, {self.total_chunks} chunks ({self.seconds:.1f}s)."
        lines = [f"Index synced in {self.seconds:.1f}s: {len(self.new)} new, {len(self.changed)} changed, "
                 f"{len(self.deleted)} deleted, {self.unchanged} unchanged files; "
                 f"+{self.chunks_added} / -{self.chunks_removed} chunks -> {self.total_chunks} total."]
        if self.rebuild_reason:
            lines.append(f"  Full rebuild: {self.rebuild_reason}")
        for label, files in (("new", self.new), ("changed", self.changed), ("deleted", self.deleted)):
            lines += [f"  {label:<8} {Path(f).name}" for f in files]
        lines += [f"  ERROR    {Path(f).name}: {msg}" for f, msg in self.errors.items()]
        return "\n".join(lines)


def previous_files(store, folder, settings):
    """
    What the manifest says is already indexed, if it can be trusted.
    Returns (files, reason): reason is "" when we can sync incrementally,
    otherwise why we must start from scratch.
    """
    manifest_path = Path(folder) / "manifest.json"
    if not manifest_path.exists():
        return {}, ("index has no manifest" if len(store) else "")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    old = manifest.get("settings", {})
    if old != settings:
        diff = ", ".join(f"{k} {old.get(k)} -> {v}" for k, v in settings.items() if old.get(k) != v)
        return {}, f"settings changed ({diff})"
    if hasattr(store, "is_consistent") and not store.is_consistent():
        return {}, "index files out of step (interrupted save?)"
    # A crash can leave EXTRA chunks (cleaned up by keep_only_sources), but
    # never fewer than the manifest promises. Fewer = the store was damaged.
    expected = sum(f["chunks"] for f in manifest["files"].values())
    if len(store) < expected:
        return {}, f"store has {len(store)} chunks but the manifest expects {expected}"
    return manifest["files"], ""


OPENING_TOKENS = 300


def opening_of(chunks):
    """
    The start of a document (title, authors, date ...), at least OPENING_TOKENS, or
    "" for a table file. Search does not find a title page well, because it has
    almost no sentences: "Who wrote the note?" has nothing to match. So the text
    is kept in the manifest, and rag/pipeline.py gives it to Gemini as one more
    source when the user asks about ONE document.
    """
    parts, size = [], 0
    for chunk in chunks:
        if any(key in chunk.metadata for key in ("table", "row", "record", "sheet")):
            continue
        parts.append(chunk.text)
        size += count_tokens(chunk.text)
        if size >= OPENING_TOKENS:      # after the chunk that crosses the limit: a scan starts
            break                       # with noise, and its author line comes late
    return "\n".join(parts)


def sync_index(data_folder=None, db_folder=None, chunk_size=None, overlap=None,
               rebuild=False, backend=None, only=None, unit=None, load=None):
    """
    Bring the index in line with the files in `data_folder`, doing as little
    work as possible. Returns (store, SyncReport).
    The index lives in db_folder/<backend>/, e.g. vector_db/chroma/.
    only: index just these file names (see find_files); others count as absent.
    load: another function in place of load_file (Phase 8.5: rag/reader.py).
    """
    start = time.time()
    data_folder = data_folder or config.get("RAG_DATA_FOLDER")   # None = the folders of the app (rag/config.py)
    db_folder = db_folder or config.get("RAG_DB_FOLDER")
    options = chunk_settings()   # Phase 3.1 / 3.2; arguments given here win
    options["unit"] = unit or options["unit"]
    options["chunk_size"] = chunk_size or options["chunk_size"]
    options["overlap"] = overlap if overlap is not None else options["overlap"]
    settings = index_settings(options["chunk_size"], options["overlap"], options["unit"],
                              options["headings"], options["paragraphs"])
    report = SyncReport()
    folder = Path(db_folder) / index_folder_name(backend_name(backend))
    store = open_store(backend_name(backend), folder)

    if rebuild:
        known, report.rebuild_reason = {}, "requested (--rebuild)"
    else:
        known, report.rebuild_reason = previous_files(store, folder, settings)
    if report.rebuild_reason:
        store.clear()

    # 1. Fingerprint every file on disk and compare with the manifest.
    on_disk = {path: file_hash(path) for path in find_files(data_folder, only)}
    unchanged = {p for p, h in on_disk.items() if p in known and known[p]["hash"] == h}
    report.new = sorted(p for p in on_disk if p not in known)
    report.changed = sorted(p for p in on_disk if p in known and p not in unchanged)
    report.deleted = sorted(p for p in known if p not in on_disk)
    report.unchanged = len(unchanged)

    # 2. Keep ONLY chunks from unchanged files. This drops changed and deleted
    #    files' chunks, and also any leftovers from an interrupted earlier run,
    #    so a file can never end up in the index twice.
    report.chunks_removed = store.keep_only_sources(unchanged)

    # 3. Load -> chunk -> embed each new or changed file. One broken file is
    #    reported and skipped (not written to the manifest, so it's retried
    #    next time) instead of stopping the whole sync.
    files = {p: known[p] for p in unchanged}
    for path in report.new + report.changed:
        try:
            chunks = chunk_documents((load or load_file)(path), **options)
            store.add_documents(chunks)
        except Exception as e:
            report.errors[path] = f"{type(e).__name__}: {e}"
            log.problem("file_failed", e, logging.WARNING, type=Path(path).suffix.lower())   # not its name: it can be private
            continue
        files[path] = {"hash": on_disk[path], "chunks": len(chunks), "opening": opening_of(chunks)}
        report.chunks_added += len(chunks)

    # 4. Save the store first, the manifest last: if we crash in between, the
    #    old manifest makes the next sync redo this work (safe), never skip it.
    if not report.nothing_changed or not (folder / "manifest.json").exists():
        store.save()
        folder.mkdir(parents=True, exist_ok=True)   # a server backend never creates it
        manifest = {"settings": settings, "files": files}
        tmp = folder / "manifest.tmp.json"
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(tmp, folder / "manifest.json")

    store.openings = {path: f.get("opening", "") for path, f in files.items()}
    report.total_chunks = len(store)
    report.seconds = time.time() - start
    return store, report


def copy_index(from_db, to_data, to_db):
    """
    Phase 8.4: give a new user a copy of a finished index (the sample files),
    whose files were copied to `to_data`. The next sync_index() then finds
    every file unchanged. Only for Qdrant; with another backend nothing is
    copied, and the sync indexes the files itself: slower, same result.
    """
    if backend_name() != "qdrant":
        return
    name = index_folder_name("qdrant")
    old, new = Path(from_db) / name, Path(to_db) / name
    manifest = json.loads((old / "manifest.json").read_text(encoding="utf-8"))
    sources = {path: str(Path(to_data) / Path(path).name) for path in manifest["files"]}
    open_store("qdrant", new).copy_from(open_store("qdrant", old), sources)
    new.mkdir(parents=True, exist_ok=True)
    manifest["files"] = {sources[path]: facts for path, facts in manifest["files"].items()}
    (new / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def close_index(db_folder, forget=False):
    """Phase 8.4: free the memory of an index. forget: the user is gone, so also delete it from a Qdrant server."""
    if backend_name() == "qdrant":
        from rag.qdrant_store import close_client, drop_collection
        folder = Path(db_folder) / index_folder_name("qdrant")
        if config.get("QDRANT_URL") and forget:
            drop_collection(folder)
        close_client(folder)


def build_index(data_folder=None, db_folder=None, chunk_size=None, overlap=None, backend=None):
    """Rebuild the whole index from scratch (Steps 1-3), saved to disk."""
    store, _ = sync_index(data_folder, db_folder, chunk_size, overlap, rebuild=True, backend=backend)
    return store


if __name__ == "__main__":
    # Try it:  python -m rag.vector_store                    (sync: only new/changed files)
    #          python -m rag.vector_store --rebuild          (everything from scratch)
    #          python -m rag.vector_store --db numpy         (pick the backend)
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--db", choices=BACKENDS, help=f"vector database (default: RAG_VECTOR_DB or {DEFAULT_BACKEND})")
    args = parser.parse_args()
    store, report = sync_index(rebuild=args.rebuild, backend=args.db)
    print(report, "\n")
    where = config.get("QDRANT_URL") if backend_name(args.db) == "qdrant" else None
    print(f"Backend: {backend_name(args.db)} | {len(store)} chunks | "
          f"{'server ' + where if where else 'folder ' + config.get('RAG_DB_FOLDER') + '/' + index_folder_name(backend_name(args.db))}")
