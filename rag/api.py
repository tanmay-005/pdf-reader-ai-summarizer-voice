"""
PHASE 7.1: A BACKEND API (FastAPI)
==================================

Until now the app was a loop in a terminal (python -m rag.pipeline). An API
lets ANY program use the same RAG code over HTTP: the web page of Phase 7.2,
a test script, or curl.

    GET  /files    the indexed files
    POST /upload   send a file: it is checked, saved to data/, and indexed
                   (only the new file: incremental indexing, Phase 2.4)
    POST /ask      {"question": ..., "conversation_id": ..., "only": [...]}
                   -> the answer, the route, the cited sources, warnings
    DELETE /files/{name}   delete a file from data/ and its chunks (Phase 7.2)
    GET  /         the web page (Phase 7.2): web/index.html, app.css, app.js

/ask calls the SAME answer_question() as the terminal app, so routing (5.2),
whole-document answers (5.3), guardrails (6.4) and citations (6.1) all work
here too, and every earlier test still measures this code.

What is new in a web server:
  - Many requests can arrive at the same time. Local Qdrant allows one user
    of its folder, and our index, tables and file list change on upload. So
    ONE lock lets one request at a time use them. (Simple and safe for one
    user on one computer; a Qdrant server would remove this limit, Phase 8.)
  - Each chat has its own conversation memory (6.2), found by its
    conversation_id. Two browser tabs never mix their follow-up questions.
  - Files come from outside. Every upload is checked: its name, its type and
    its size, BEFORE anything is written.

Run it (only this computer can connect: 127.0.0.1):

    python -m rag.api
    then open http://127.0.0.1:8000        (the web page, Phase 7.2)
           or http://127.0.0.1:8000/docs   (FastAPI makes a test page)
"""

import threading
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag.generator import NOT_FOUND_ANSWER, split_citations, use_fallback_model, user_message
from rag.guardrails import check_question, flagged_sources, guardrails_enabled, links_not_in_sources
from rag.loaders import LOADERS
from rag.memory import Conversation, condense
from rag.pipeline import answer_question, passages_answer
from rag.retriever import files_named_in, format_source, list_files, load_or_build_store, resolve_files
from rag.router import route_note
from rag.table_qa import TableDB
from rag.vector_store import sync_index

DATA_FOLDER = Path("data")
WEB_FOLDER = Path(__file__).resolve().parent.parent / "web"   # the page of Phase 7.2
MAX_UPLOAD_MB = 20            # a bigger file is refused before it is saved
MAX_CONVERSATIONS = 200       # the oldest conversation is forgotten after this
SOURCE_TEXT_CHARS = 1500      # how much of each source's text /ask returns


class State:
    """Everything the requests share. Only use it while holding `lock`."""
    lock = threading.Lock()
    store = None
    tables = None
    files = {}                                   # {stored source: type}, as list_files()
    conversations = OrderedDict()                # conversation_id -> Conversation

    @classmethod
    def load(cls, sync=False):
        """Open (or bring up to date) the index, then the tables and the file list."""
        if sync:
            cls.store, report = sync_index(str(DATA_FOLDER))
        else:
            cls.store, report = load_or_build_store(str(DATA_FOLDER), verbose=False), None
        cls.tables = TableDB(str(DATA_FOLDER))
        cls.files = list_files(cls.store)
        return report

    @classmethod
    def conversation(cls, conversation_id):
        """The conversation with this id; a new one (and a new id) if unknown."""
        if conversation_id not in cls.conversations:
            conversation_id = conversation_id or uuid.uuid4().hex
            cls.conversations[conversation_id] = Conversation()
            while len(cls.conversations) > MAX_CONVERSATIONS:
                cls.conversations.popitem(last=False)   # forget the oldest
        cls.conversations.move_to_end(conversation_id)
        return conversation_id, cls.conversations[conversation_id]


@asynccontextmanager
async def lifespan(app):
    use_fallback_model()         # the main model's daily limit used up -> the fallback model
    with State.lock:
        State.load()             # once, when the server starts
    yield


app = FastAPI(title="Question any document", lifespan=lifespan)


# ---------------------------------------------------------------- /files

@app.get("/files")
def get_files():
    with State.lock:
        per_file = {}
        for m in State.store.all_metadata():          # Phase 7.2: chunks per file, for "Delete? (N parts)"
            per_file[m["source"]] = per_file.get(m["source"], 0) + 1
        return {"files": [{"name": Path(s).name, "type": kind, "chunks": per_file.get(s, 0)}
                          for s, kind in sorted(State.files.items())],
                "chunks": len(State.store)}


@app.delete("/files/{name}")
def delete_file(name: str):
    """
    Phase 7.2: delete a document. The file is removed from data/, then the
    same incremental sync as /upload removes its chunks (sync_index keeps
    only the chunks of files that still exist).

    Only a file that is IN the index can be deleted, and only by its plain
    name: "../.env", "x/y.pdf" or a file that is not indexed is refused.
    """
    try:
        safe = safe_upload_name(name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if safe != name:                                   # it had a folder part
        raise HTTPException(400, "Give only the file name.")

    with State.lock:
        source = next((s for s in State.files if Path(s).name == name), None)
        path = DATA_FOLDER / name
        if source is None or not path.is_file():
            raise HTTPException(404, f"There is no document named {name}.")
        path.unlink()
        report = State.load(sync=True)
    return {"name": name, "chunks_removed": report.chunks_removed, "total_chunks": report.total_chunks}


# ---------------------------------------------------------------- /upload

def safe_upload_name(filename):
    """
    The name to save an uploaded file under, inside data/. Raise ValueError
    (with a message for the user) if the file must be refused.

    `filename` comes from the user's computer, so it can be anything:
    "report.pdf", "../../.env", "C:\\Windows\\x.pdf", "", "notes.exe" ...

    A file with the same name REPLACES the old one (an updated version of a
    document): incremental indexing then re-reads it, and /upload says
    "replaced": true.
    """
    name = Path(filename.replace("\\", "/")).name.strip()   # drop every folder part, on any system
    if not name or name in (".", "..") or name.startswith("."):
        raise ValueError("The file has no usable name.")
    if any(c in '<>:"|?*' or ord(c) < 32 for c in name):   # not allowed in Windows file names
        raise ValueError("The file name has characters that are not allowed (< > : \" | ? *).")
    if len(name) > 150:
        raise ValueError("The file name is too long (more than 150 characters).")
    suffix = Path(name).suffix.lower()
    if suffix not in LOADERS:
        raise ValueError(f"This file type cannot be read ({suffix or 'no extension'}). "
                         f"Use one of: {', '.join(sorted(LOADERS))}")
    return name


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    try:
        name = safe_upload_name(file.filename or "")
    except ValueError as e:
        raise HTTPException(400, str(e))
    content = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)   # never read more than the limit + 1 byte
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"The file is bigger than {MAX_UPLOAD_MB} MB.")
    if not content:
        raise HTTPException(400, "The file is empty.")

    with State.lock:
        path = DATA_FOLDER / name
        replaced = path.exists()
        path.write_bytes(content)
        report = State.load(sync=True)           # indexes only new or changed files
    error = next((e for p, e in report.errors.items() if Path(p).name == name), None)
    if error:
        raise HTTPException(422, f"The file was saved but could not be read: {error}")
    return {"name": name, "replaced": replaced, "chunks_added": report.chunks_added,
            "total_chunks": report.total_chunks, "seconds": round(report.seconds, 1)}


# ---------------------------------------------------------------- /ask

class AskRequest(BaseModel):
    question: str
    conversation_id: str | None = None   # None: start a new conversation
    only: list[str] | None = None         # file names or types, as /only in the terminal app

    # The example on the /docs page ("Try it out"). Without it, FastAPI fills
    # every field with "string", and "only": ["string"] means a file named "string".
    model_config = {"json_schema_extra": {"examples": [{"question": "Which planet has the most moons?"}]}}


def source_list(answer, results):
    """Phase 6.1 for the web: every source with its number and whether the answer cites it."""
    numbered = list(enumerate(results, start=1))
    if NOT_FOUND_ANSWER in answer:
        cited_numbers = set()
    else:
        cited, _, _ = split_citations(answer, results)
        cited_numbers = {n for n, _ in cited} or {n for n, _ in numbered}   # cites none: show all
    return [{"n": n, "source": format_source(r.metadata), "cited": n in cited_numbers,
             "text": r.text[:SOURCE_TEXT_CHARS]} for n, r in numbered]


def warnings_for(answer, results):
    """Phase 6.4: the same warnings the terminal app prints."""
    if not guardrails_enabled():
        return []
    found = [f"Source [{n}] ({format_source(results[n - 1].metadata)}) contains text that looks like "
             f"instructions to an AI. It was treated as data only." for n, _ in flagged_sources(results)]
    links = links_not_in_sources(answer, results)
    if links:
        found.append(f"The answer contains {', '.join(links)}, which is not in the sources. Do not trust it.")
    return found


def gemini_error(e):
    """A short plain message for the user (user_message in rag/generator.py).
    The full error is printed on the server."""
    print(f"/ask failed: {type(e).__name__}: {e}")
    status, message = user_message(e)
    return HTTPException(status, message)


@app.post("/ask")
def ask(request: AskRequest):
    question = request.question.strip()
    problem = check_question(question) if question else "Write a question."
    if problem:
        raise HTTPException(400, problem)

    with State.lock:
        conversation_id, conversation = State.conversation(request.conversation_id)
        only = None
        if request.only:
            only, unknown = resolve_files(State.files, request.only)
            if unknown:
                raise HTTPException(400, f"No file or type matches {unknown}.")
        try:
            standalone = condense(conversation, question)      # Phase 6.2: follow-up questions
            sources = files_named_in(standalone, State.files) or only
            answer, results, route, detail = answer_question(State.store, State.tables, standalone,
                                                             sources=sources, files=State.files)
        except Exception as e:   # no API key, no internet, quota used up ...
            passages = passages_answer(State.store, standalone, e, sources)
            if passages is None:
                raise gemini_error(e)
            print(f"/ask: Gemini failed ({type(e).__name__}), so only passages were sent")
            message, results = passages   # not added to the conversation: it is not an answer
            return {
                "answer": message,
                "passages_only": True,      # no AI answer: the page shows the passages open
                "conversation_id": conversation_id,
                "understood_as": standalone if standalone != question else None,
                "route": "search",
                "detail": "passages only (Gemini could not answer)",
                "searched_only": [Path(s).name for s in sources] if sources else None,
                "sources": [{"n": n, "source": format_source(r.metadata), "cited": True,
                             "text": r.text[:SOURCE_TEXT_CHARS]} for n, r in enumerate(results, start=1)],
                "warnings": [],
            }
        conversation.add(standalone, answer, results)

    return {
        "answer": answer,
        "passages_only": False,
        "conversation_id": conversation_id,
        "understood_as": standalone if standalone != question else None,
        "route": route,                 # "search", "table" or "document"
        "detail": detail,               # the SQL, or the files read, or why search was used
        "searched_only": [Path(s).name for s in sources] if sources else None,
        "sources": source_list(answer, results),
        "warnings": ([note] if (note := route_note(route, detail)) else []) + warnings_for(answer, results),
    }


@app.post("/new")
def new_conversation(conversation_id: str):
    """Forget a conversation (the terminal app's /new)."""
    with State.lock:
        State.conversations.pop(conversation_id, None)
    return {"forgotten": conversation_id}


# ---------------------------------------------------------------- the web page

@app.get("/", include_in_schema=False)
def page():
    return FileResponse(WEB_FOLDER / "index.html")


app.mount("/web", StaticFiles(directory=WEB_FOLDER), name="web")   # app.css, app.js


@app.middleware("http")
async def security_headers(request, call_next):
    """
    Phase 7.2: rules for the browser. The page loads scripts, styles, images
    and fonts ONLY from this server (no CDN, nothing from an answer or a
    document), and no other site may show it in a frame.
    """
    response = await call_next(request)
    if not request.url.path.startswith(("/docs", "/openapi.json", "/redoc")):   # /docs loads its own CDN files
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)   # 127.0.0.1: only this computer can connect
