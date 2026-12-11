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

We build this from scratch with numpy so you can see what a vector database
really does. Later we'll swap in a real one (Chroma / FAISS / Qdrant), which
does the same job faster and with more features.
"""

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rag.chunking import chunk_documents
from rag.embeddings import MODEL_NAME, embed_texts
from rag.loaders import LOADERS, load_file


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

    def save(self, folder="vector_db"):
        folder = Path(folder)
        folder.mkdir(exist_ok=True)
        records = [{"text": t, "metadata": m} for t, m in zip(self.texts, self.metadata)]
        # Write to a temporary file, then swap it in: a crash mid-write can
        # never leave a half-written file behind (os.replace is all-or-nothing).
        with open(folder / "vectors.tmp.npy", "wb") as f:
            np.save(f, self.vectors)
        (folder / "chunks.tmp.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        os.replace(folder / "vectors.tmp.npy", folder / "vectors.npy")
        os.replace(folder / "chunks.tmp.json", folder / "chunks.json")

    @classmethod
    def load(cls, folder="vector_db"):
        folder = Path(folder)
        store = cls()
        store.vectors = np.load(folder / "vectors.npy")
        records = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        store.texts = [r["text"] for r in records]
        store.metadata = [r["metadata"] for r in records]
        return store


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
INDEX_VERSION = 1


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


def find_files(data_folder):
    """Every supported file in the folder and sub-folders, as path strings."""
    return [str(p) for p in sorted(Path(data_folder).rglob("*"))
            if p.is_file() and p.suffix.lower() in LOADERS]


def index_settings(chunk_size, overlap):
    """Everything that changes the chunks or vectors. If any of it changes, rebuild all."""
    return {"index_version": INDEX_VERSION, "embedding_model": MODEL_NAME,
            "chunk_size": chunk_size, "overlap": overlap}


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


def load_previous_index(db_folder, settings):
    """
    The saved store + manifest, if they exist and were built with the same
    settings. Otherwise an empty store and the reason we start from scratch.
    """
    db = Path(db_folder)
    manifest_path = db / "manifest.json"
    if not (db / "vectors.npy").exists():
        return VectorStore(), {}, "no index yet"
    if not manifest_path.exists():
        return VectorStore(), {}, "index has no manifest (built before Phase 2.4)"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    old = manifest.get("settings", {})
    if old != settings:
        diff = ", ".join(f"{k} {old.get(k)} -> {v}" for k, v in settings.items() if old.get(k) != v)
        return VectorStore(), {}, f"settings changed ({diff})"
    store = VectorStore.load(db)
    if len(store.vectors) != len(store.texts):
        return VectorStore(), {}, "index files out of step (interrupted save?)"
    return store, manifest["files"], ""


def sync_index(data_folder="data", db_folder="vector_db", chunk_size=200, overlap=40, rebuild=False):
    """
    Bring the index in line with the files in `data_folder`, doing as little
    work as possible. Returns (store, SyncReport).
    """
    start = time.time()
    settings = index_settings(chunk_size, overlap)
    report = SyncReport()

    if rebuild:
        store, known, report.rebuild_reason = VectorStore(), {}, "requested (--rebuild)"
    else:
        store, known, report.rebuild_reason = load_previous_index(db_folder, settings)
    if report.rebuild_reason == "no index yet":
        report.rebuild_reason = ""                 # a first build isn't a "rebuild"

    # 1. Fingerprint every file on disk and compare with the manifest.
    on_disk = {path: file_hash(path) for path in find_files(data_folder)}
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
            chunks = chunk_documents(load_file(path), chunk_size, overlap)
            store.add_documents(chunks)
        except Exception as e:
            report.errors[path] = f"{type(e).__name__}: {e}"
            continue
        files[path] = {"hash": on_disk[path], "chunks": len(chunks)}
        report.chunks_added += len(chunks)

    # 4. Save the store first, the manifest last: if we crash in between, the
    #    old manifest makes the next sync redo this work (safe), never skip it.
    if not report.nothing_changed or not (Path(db_folder) / "manifest.json").exists():
        store.save(db_folder)
        manifest = {"settings": settings, "files": files}
        tmp = Path(db_folder) / "manifest.tmp.json"
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(tmp, Path(db_folder) / "manifest.json")

    report.total_chunks = len(store)
    report.seconds = time.time() - start
    return store, report


def build_index(data_folder="data", db_folder="vector_db", chunk_size=200, overlap=40):
    """Rebuild the whole index from scratch (Steps 1-3), saved to disk."""
    store, _ = sync_index(data_folder, db_folder, chunk_size, overlap, rebuild=True)
    return store


if __name__ == "__main__":
    # Try it:  python -m rag.vector_store            (sync: only new/changed files)
    #          python -m rag.vector_store --rebuild  (everything from scratch)
    import sys
    store, report = sync_index(rebuild="--rebuild" in sys.argv)
    print(report, "\n")
    print(f"Indexed {len(store)} chunks -> vector_db/")
    print(f"vectors array shape: {store.vectors.shape}   (rows = chunks, columns = numbers per embedding)\n")

    # Prove that saving + loading gives back exactly the same data.
    loaded = VectorStore.load()
    print("Reloaded from disk:", len(loaded), "chunks,",
          "vectors identical:", np.array_equal(store.vectors, loaded.vectors))
    print("\nChunk 0 metadata:", loaded.metadata[0])
    print("Chunk 0 text:    ", loaded.texts[0].replace("\n", " | "))
    print("Chunk 0 vector:  ", np.round(loaded.vectors[0][:5], 3), "... (384 numbers)")
