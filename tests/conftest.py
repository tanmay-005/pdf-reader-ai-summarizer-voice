"""
What all tests share (Phase 8.3).

Three promises:
  1. No test reads the real .env file, so no test has the real key.
  2. No test calls Gemini. A fake one answers (FakeGemini); a test that forgets
     to choose one fails with a clear message.
  3. No test reads or writes the user's documents. The app gets its own
     folders, with copies of the public sample files.

Run all:            python -m pytest
Only the fast ones: python -m pytest -m "not models"
"""

import os
import shutil
import tempfile
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import dotenv
import pytest

# This block must run before any "import rag...": the app reads some settings while it loads.
os.chdir(Path(__file__).resolve().parent.parent)           # the paths "data/" and "eval/" start here
dotenv.load_dotenv = lambda *args, **kwargs: False         # promise 1
for name in list(os.environ):
    if name.startswith(("RAG_", "GEMINI_", "QDRANT_")):    # the settings of this computer do not count
        del os.environ[name]
HOME = Path(tempfile.mkdtemp(prefix="doctalkie_tests_"))   # promise 3
os.environ.update(GEMINI_API_KEY="not-a-real-key", RAG_DATA_FOLDER=str(HOME / "docs"),
                  RAG_DB_FOLDER=str(HOME / "index"), RAG_LOG_FOLDER=str(HOME / "logs"),
                  RAG_USERS_FOLDER=str(HOME / "users"))

from google.genai import errors                            # noqa: E402

from rag import generator, log, monitor                 # noqa: E402
from rag.evaluation import load_eval_documents             # noqa: E402

SAMPLES = sorted(load_eval_documents())                    # the 11 public files, not all of data/


def pytest_sessionfinish(session):
    from rag.qdrant_store import close_clients
    close_clients()
    for handler in list(log.logger.handlers):
        handler.close()
    shutil.rmtree(HOME, ignore_errors=True)


def gemini_error(code, message="The model is overloaded.", status="UNAVAILABLE"):
    """An error exactly as the Gemini library raises it."""
    kind = errors.ServerError if code >= 500 else errors.ClientError
    return kind(code, {"error": {"code": code, "message": message, "status": status}})


class FakeGemini:
    """
    Answers like Gemini, without the internet. Change the attributes in a test:
      route    what the router decides: ("search", ""), ("table", sql) or ("document", file)
      answer   the text of the answer
      complete the follow-up question, completed
      error    an exception that every call raises; answer_error: only the answer call
      calls    what was asked: "route", "complete" or "answer"
    """

    def __init__(self):
        self.route, self.answer, self.complete = ("search", ""), "The answer [1].", "A complete question?"
        self.error = self.answer_error = None
        self.calls, self.prompts = [], []

    def generate_content(self, model=None, contents=None, config=None):
        schema = getattr(config, "response_schema", None)
        kind = {"RouteReply": "route", "Standalone": "complete"}.get(getattr(schema, "__name__", ""), "answer")
        self.calls.append(kind)
        self.prompts.append(str(contents))
        if self.error or (kind == "answer" and self.answer_error):
            raise self.error or self.answer_error
        if kind == "route":
            route, value = self.route
            return SimpleNamespace(parsed=schema(route=route, sql=value if route == "table" else "",
                                                 document=value if route == "document" else ""))
        if kind == "complete":
            return SimpleNamespace(parsed=schema(question=self.complete))
        return SimpleNamespace(text=self.answer)

    def generate_content_stream(self, **request):
        for word in self.generate_content(**request).text.split(" "):
            yield SimpleNamespace(text=word + " ")


class NoGemini:
    def __getattr__(self, name):
        raise AssertionError("This test calls Gemini. Use the fixture `gemini` (a fake one).")


@pytest.fixture(autouse=True)
def no_real_gemini(monkeypatch):
    """Promise 2, for every test. Also: a retry does not really wait."""
    monkeypatch.setattr(generator, "_client", generator.QuotaAwareClient(SimpleNamespace(models=NoGemini())))
    monkeypatch.setattr(generator, "_sleep", lambda seconds: None)
    monkeypatch.setattr(generator, "_fallback", None)
    monkeypatch.setattr(generator, "_used_up", {})


@pytest.fixture(autouse=True)
def fresh_monitor(monkeypatch):
    """The server keeps these between requests; a test must not see those of the test before."""
    monkeypatch.setattr(monitor, "_kept", {})
    monkeypatch.setattr(monitor, "_last", deque(maxlen=monitor.STREAK))


@pytest.fixture
def gemini(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr(generator, "_client", generator.QuotaAwareClient(SimpleNamespace(models=fake)))
    return fake


@pytest.fixture(scope="session")
def web():
    """The real server (FastAPI) with the sample files, without a network."""
    from fastapi.testclient import TestClient
    from rag import api
    docs = HOME / "docs"
    docs.mkdir(exist_ok=True)
    for name in SAMPLES:
        shutil.copy(Path("data") / name, docs / name)
    with TestClient(api.app, raise_server_exceptions=False) as client:
        client.docs = docs
        yield client


@pytest.fixture
def events():
    """events("question") = all lines of this kind in the log, the newest last."""
    return lambda name=None: [e for e in log.read_events() if name in (None, e["event"])]
