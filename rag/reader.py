"""
READ FILES FROM STRANGERS IN A SEPARATE PROCESS (Phase 8.5)
===========================================================

A damaged or evil file can keep a reader busy for hours, or crash it. Python
cannot stop a thread, but it can end a process. So with RAG_ACCOUNTS=on:

    server  --- "read this path" (one line of JSON) --->  worker process
    server  <-- the documents    (one line of JSON) ----  worker process

  - Longer than RAG_FILE_SECONDS: the worker is ended, the user gets a
    message, and the next file gets a new worker.
  - The worker crashes: the same, the server goes on.
  - The worker has no secrets: the keys are empty in its environment.
  - The answer is JSON, not pickle: reading a pickle can run code.
  - The worker does not load the search model (about 1 GB of memory). The PDF
    reader needs only its word list, so the server sends that at the start.

Small files can also become very big: 1 MB of .docx (a ZIP file) can unpack to
many GB, a "zip bomb". The size inside is checked before anything is unpacked.
"""

import json
import os
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

from rag import config

MAX_UNPACKED_MB = 300
MAX_TEXT_CHARS = 3_000_000        # about 1000 pages; more would keep the search model busy for minutes
MAX_MEMORY = 4 * 2**30             # for the worker, on Linux
START_SECONDS = 60


class FileRefused(Exception):
    """The text is for the user."""


def check_zip(path):
    """.docx, .xlsx and .pptx are ZIP files: how big are they inside?"""
    if not zipfile.is_zipfile(path):
        return
    with zipfile.ZipFile(path) as z:
        if sum(i.file_size for i in z.infolist()) > MAX_UNPACKED_MB * 2**20:
            raise FileRefused("This file is too big when it is unpacked.")


class Reader:
    """One worker process. Files of all users are read one after the other."""

    def __init__(self):
        self.lock = threading.Lock()
        self.process = None

    def _start(self):
        env = {**config.without_secrets(), "PYTHONIOENCODING": "utf-8"}
        self.process = subprocess.Popen([sys.executable, "-m", "rag.reader"], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                                        cwd=Path(__file__).resolve().parent.parent)
        from rag.loaders import common_words
        self.process.stdin.write(json.dumps(sorted(common_words())).encode() + b"\n")
        self.process.stdin.flush()
        if not self._line(START_SECONDS):
            raise RuntimeError("the file reader does not start")

    def _line(self, seconds):
        """The next line of the worker. b"": it crashed, or the time was over and it was ended."""
        process = self.process
        self.late = False

        def end():
            self.late = True
            process.kill()
        timer = threading.Timer(seconds, end)
        timer.start()
        try:
            return process.stdout.readline()
        finally:
            timer.cancel()

    def warm_up(self):
        """Start the worker now, so that the first upload does not wait for it."""
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                self._start()

    def load(self, path):
        """The same result as loaders.load_file(path), or FileRefused."""
        from rag.loaders import Document
        check_zip(path)
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                self._start()
            try:
                self.process.stdin.write((json.dumps(str(Path(path).resolve())) + "\n").encode())
                self.process.stdin.flush()
                line = self._line(config.get("RAG_FILE_SECONDS"))
            except OSError:                        # it crashed just now
                line = b""
            if not line.endswith(b"\n"):
                late = self.late
                self._stop()
                if late:
                    raise FileRefused("This file takes too long to read. Try a smaller part of it.")
                raise RuntimeError("the file reader crashed")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        if sum(len(text) for text, _ in reply["documents"]) > MAX_TEXT_CHARS:
            raise FileRefused("This file has too much text. Try a smaller part of it.")
        # The metadata has the path: give it back as the caller wrote it.
        return [Document(text, {**metadata, "source": str(path)}) for text, metadata in reply["documents"]]

    def _stop(self):
        process, self.process = self.process, None
        if process:
            process.kill()
            process.wait()
            process.stdin.close()
            process.stdout.close()

    def close(self):
        with self.lock:
            self._stop()


READER = Reader()


def work():
    """The worker: one path in, one line out, until the server ends."""
    # Some libraries print. That must not come between the lines: keep the real
    # output for us, and send every print() to nowhere.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (MAX_MEMORY, MAX_MEMORY))
    except ImportError:                            # Windows does not have it
        pass
    from rag import loaders
    words = set(json.loads(sys.stdin.buffer.readline()))
    loaders.common_words = lambda: words
    out.write(b"ready\n")
    out.flush()
    for line in sys.stdin.buffer:
        try:
            reply = {"documents": [[d.text, d.metadata] for d in loaders.load_file(json.loads(line))]}
        except Exception as e:                     # also MemoryError
            reply = {"error": type(e).__name__}    # not the text of the error: it can quote the file
        out.write(json.dumps(reply).encode() + b"\n")
        out.flush()


if __name__ == "__main__":
    work()
