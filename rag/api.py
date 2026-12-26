"""
PHASE 7.1: A BACKEND API (FastAPI)
==================================

Until now the app was a loop in a terminal (python -m rag.pipeline). An API
lets ANY program use the same RAG code over HTTP: the web page of Phase 7.2,
a test script, or curl.

    GET  /me       who am I? The page asks this first (Phase 8.4)
    POST /guest    "Try as guest": a new user with the sample files
    GET  /login/google   "Sign in with Google"; POST /logout ends the session
    POST /leave    delete the user with all files and chats
    GET  /chats    all chats of the user; DELETE one or all, PATCH the title
    GET  /health   is the app healthy? For an uptime service (Phase 8.6)
    GET  /status   the numbers of the app, only for the admin; the data is /stats
    GET  /files    the indexed files
    POST /upload   send a file: it is checked, saved to data/, and indexed
                   (only the new file: incremental indexing, Phase 2.4)
    POST /ask      {"question": ..., "conversation_id": ..., "only": [...]}
                   -> the answer, the route, the cited sources, warnings
    POST /ask/stream   the same question, but the answer comes WHILE Gemini
                   writes it, as lines of JSON (streaming, see below)
    DELETE /files/{name}   delete a file from data/ and its chunks (Phase 7.2)
    GET  /         the web page (Phase 7.2): web/index.html, app.css, app.js

/ask calls the SAME answer_question() as the terminal app, so routing (5.2),
whole-document answers (5.3), guardrails (6.4) and citations (6.1) all work
here too, and every earlier test still measures this code.

What is new in a web server:
  - Many requests can arrive at the same time, and an upload changes the index,
    the tables and the file list. So a lock lets one request at a time use
    them. Since Phase 8.4 each user has a space with its own lock
    (rag/spaces.py): users do not wait for each other.
  - With RAG_ACCOUNTS=on, every request needs a user (current_user, below).
  - Each chat has its own conversation memory (6.2), found by its
    conversation_id. Two browser tabs never mix their follow-up questions.
  - Each chat also keeps its answers for an hour (rag/session_cache.py): the
    same question again needs no Gemini call.
  - Files come from outside. Every upload is checked: its name, its type and
    its size, BEFORE anything is written.

Run it (only this computer can connect: 127.0.0.1):

    python -m rag.api
    then open http://127.0.0.1:8000        (the web page, Phase 7.2)
           or http://127.0.0.1:8000/docs   (FastAPI makes a test page)
"""

import asyncio
import json
import logging
import sqlite3
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag import config, log
config.stop_if_wrong()     # Phase 8.1: before the slow imports, which already read settings
from rag.generator import (BUSY_MESSAGE, NOT_FOUND_ANSWER, split_citations, time_limit, use_fallback_model,
                           user_message)
from rag.guardrails import check_question, flagged_sources, guardrails_enabled, links_not_in_sources
from rag.loaders import LOADERS
from rag import chats, google_login, limits, memory, monitor, users
from rag.memory import condense
from rag.pipeline import AnswerPrinter, answer_question, passages_answer, streaming_enabled
from rag.retriever import format_source, resolve_files
from rag.reader import READER
from rag.router import route_note
from rag.session_cache import stands_alone
from rag.small_talk import small_talk
from rag.spaces import Spaces
from rag.users import User

WEB_FOLDER = Path(__file__).resolve().parent.parent / "web"   # the page of Phase 7.2
MAX_UPLOAD_MB = config.get("RAG_MAX_UPLOAD_MB")          # a bigger file is refused before it is saved
SOURCE_TEXT_CHARS = 1500      # how much of each source's text /ask returns


SPACES = Spaces()             # Phase 8.4: the documents, index and chats of each user
COOKIE = "doctalkie_session"
LOGIN_COOKIE = "doctalkie_login"   # only while the user is at Google
COOKIE_SECONDS = 30 * 24 * 3600   # the browser forgets it then; the server decides earlier (rag/users.py)
CLEAN_EVERY = 600             # seconds between two looks for guests who did not come back


@asynccontextmanager
async def lifespan(app):
    log.start()                  # Phase 8.2: logs/app.log
    begin = time.monotonic()
    use_fallback_model()         # the main model's daily limit used up -> the fallback model
    stop = threading.Event()
    users.prepare()
    if config.get("RAG_ACCOUNTS"):
        SPACES.prepare_samples()
        threading.Thread(target=clean_up_often, args=(stop,), daemon=True).start()
        threading.Thread(target=warm_up_reader, daemon=True).start()
        facts = {"accounts": "on", "users": len(users.all_ids() - {users.OWNER.id})}
    else:
        with SPACES.use(users.OWNER) as space:       # open it now, so that the first question is fast
            facts = {"files": len(space.files), "chunks": len(space.store)}
    log.event("start", "Ready", **facts, model=config.get("GEMINI_MODEL"), seconds=round(time.monotonic() - begin, 1))
    yield
    stop.set()
    SPACES.close()
    READER.close()
    log.event("stop")


def limit_error(e):
    """The answer for a LimitReached. A stream has the status 200, so it needs this line in the log."""
    log.event("limit", what=e.what)
    return HTTPException(429, str(e))


def warm_up_reader():
    try:
        READER.warm_up()
    except Exception as e:               # the first upload tries again
        log.problem("reader_failed", e)


def clean_up_often(stop):
    while True:
        try:
            SPACES.clean_up()
        except Exception as e:           # must not end this thread: the next look can work
            log.problem("clean_up_failed", e)
        if stop.wait(CLEAN_EVERY):
            return


app = FastAPI(title="DocTalkie", lifespan=lifespan)


# ---------------------------------------------------------------- who is it? (Phase 8.4)

def current_user(request: Request):
    """
    The user of this request. Every address that touches documents or chats
    has `user: User = Depends(current_user)`, and without a valid cookie it
    ends here with 401. tests/test_users.py checks that none was forgotten.
    """
    if not config.get("RAG_ACCOUNTS"):
        return users.OWNER
    user = users.user_of(request.cookies.get(COOKIE))
    if user is None:
        raise HTTPException(401, "Your session has ended. Start again.")
    return user


def is_admin(user):
    """May this user see the numbers of the app? On your own computer: the owner."""
    email = config.get("RAG_ADMIN_EMAIL").lower()
    return user == users.OWNER or bool(email) and user.kind == "google" and user.name.lower() == email


def about(user):
    """What the page may know. `key`: under this name the browser saves the chats of this user."""
    return {"kind": user.kind, "name": user.name, "key": user.id[:12], "admin": is_admin(user)}


@app.get("/me")
def me(request: Request):
    """The page asks this first: show the app, or the start screen?"""
    accounts = config.get("RAG_ACCOUNTS")
    user = users.user_of(request.cookies.get(COOKIE)) if accounts else users.OWNER
    return {"accounts": accounts, "user": about(user) if user else None, "guest_hours": config.get("RAG_GUEST_HOURS"),
            "google": google_login.available()}


def give_cookie(response, request, name, value, seconds):
    """
    HttpOnly, SameSite: see rag/users.py. secure: with https, never send it without
    encryption. A proxy can take the https away before us, so the public address counts too.
    """
    response.set_cookie(name, value, max_age=seconds, httponly=True, samesite="lax",
                        secure=request.url.scheme == "https" or google_login.is_https())


@app.post("/guest")
def start_as_guest(request: Request, response: Response):
    """"Try as guest": a new user with the sample files, and the cookie."""
    if not config.get("RAG_ACCOUNTS"):
        raise HTTPException(404, "This app has only one user.")
    user = users.user_of(request.cookies.get(COOKIE))
    if user is None:
        try:
            limits.start_guest(request.client.host if request.client else "")
        except limits.LimitReached as e:
            raise limit_error(e)
        user, token = users.new_guest()
        try:
            SPACES.fill_with_samples(user)
        except Exception:
            SPACES.delete(user.id)       # no half-made user
            raise
        give_cookie(response, request, COOKIE, token, COOKIE_SECONDS)
        log.event("guest", user=user.id[:8])
    return about(user)


@app.post("/leave")
def leave(response: Response, user: User = Depends(current_user)):
    """Delete the user (a guest, or an account), the files and the chats now."""
    if user == users.OWNER:
        raise HTTPException(400, "The owner of this computer cannot be deleted.")
    SPACES.delete(user.id)
    response.delete_cookie(COOKIE)
    log.event("user_deleted", user=user.id[:8], kind=user.kind)
    return {"left": True}


@app.get("/limits")
def get_limits(user: User = Depends(current_user)):
    """How much of today is left? For the settings menu (rag/limits.py)."""
    if user == users.OWNER:
        return {}
    with SPACES.use(user) as space:
        return limits.overview(user, space)


# ---- Google (rag/google_login.py explains the steps)

def needs_google():
    if not google_login.available():
        raise HTTPException(404, "Sign-in with Google is not set up.")


@app.get("/login/google", dependencies=[Depends(needs_google)])
def google_begin(request: Request):
    """To Google. The state also goes into a cookie: only this browser can finish the sign-in."""
    home = google_login.public_url()
    # "localhost" and "127.0.0.1" are the same computer, but not the same site for cookies.
    if {request.url.hostname, urlsplit(home).hostname} == {"localhost", "127.0.0.1"}:
        return RedirectResponse(home + "/login/google", 303)
    address, state = google_login.begin()
    response = RedirectResponse(address, 303)
    give_cookie(response, request, LOGIN_COOKIE, state, users.LOGIN_SECONDS)
    return response


@app.get(google_login.CALLBACK, dependencies=[Depends(needs_google)])
def google_end(request: Request, code: str = "", state: str = "", error: str = ""):
    """Back from Google. The page gets only one word about a problem: /?login=failed."""
    token = None
    if error:
        problem = "cancelled" if error == "access_denied" else "failed"
        log.event("sign_in", outcome=problem)
    else:
        try:
            person = google_login.finish(code, state, request.cookies.get(LOGIN_COOKIE))
            token, problem = sign_in(person, request.cookies.get(COOKIE)), None
        except google_login.LoginError as e:
            problem = "failed"
            log.event("sign_in", level=logging.WARNING, outcome=problem, why=str(e))
    response = RedirectResponse(f"/?login={problem}" if problem else "/", 303)
    response.delete_cookie(LOGIN_COOKIE)
    if token:
        give_cookie(response, request, COOKIE, token, COOKIE_SECONDS)
    return response


def sign_in(person, old_token):
    """
    The token of a NEW session for this person; a first sign-in makes the account.
    A guest keeps the files and chats. The old token ends: somebody who knew it
    must not be in the account now ("session fixation").
    """
    before = users.user_of(old_token)
    guest = before if before and before.kind == "guest" else None
    account, outcome = users.google_user(person), "known"
    if account is None:
        try:
            outcome = "guest_became_user" if guest else "new"
            account = users.guest_to_google(guest, person) if guest else users.new_google_user(person)
        except sqlite3.IntegrityError:           # two sign-ins at the same moment: the other one made it
            account, outcome = users.google_user(person), "known"
            if account is None:                  # or the guest was deleted at this moment
                raise google_login.LoginError("the guest is gone") from None
    if outcome == "new":
        try:
            SPACES.fill_with_samples(account)
        except Exception:
            SPACES.delete(account.id)
            raise
    elif outcome == "known" and guest:
        try:
            SPACES.move_guest(guest, account)
        except Exception as e:                   # the sign-in still works, and the guest stays for some hours
            log.problem("move_guest_failed", e)
    users.end_session(old_token)
    log.event("sign_in", outcome=outcome, user=account.id[:8])
    return users.new_session(account.id)


@app.post("/logout")
def logout(request: Request, response: Response, user: User = Depends(current_user)):
    """End this session. The files and chats stay for the next sign-in."""
    users.end_session(request.cookies.get(COOKIE))
    response.delete_cookie(COOKIE)
    return {"signed_out": True}


# ---------------------------------------------------------------- /files

@app.get("/files")
def get_files(user: User = Depends(current_user)):
    with SPACES.use(user) as space, space.lock:
        per_file = {}
        for m in space.store.all_metadata():          # Phase 7.2: chunks per file, for "Delete? (N parts)"
            per_file[m["source"]] = per_file.get(m["source"], 0) + 1
        return {"files": [{"name": Path(s).name, "type": kind, "chunks": per_file.get(s, 0)}
                          for s, kind in sorted(space.files.items())],
                "chunks": len(space.store),
                "max_upload_mb": MAX_UPLOAD_MB}       # the page checks the size before it sends a file


@app.delete("/files/{name}")
def delete_file(name: str, user: User = Depends(current_user)):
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

    with SPACES.use(user) as space, space.lock:
        source = next((s for s in space.files if Path(s).name == name), None)
        path = space.docs / name
        if source is None or not path.is_file():
            raise HTTPException(404, f"There is no document named {name}.")
        path.unlink()
        report = space.load()
    log.event("delete", type=Path(name).suffix.lower(), chunks=report.chunks_removed)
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
    name = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()   # drop every folder part, the same on every system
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
def upload(file: UploadFile = File(...), user: User = Depends(current_user)):
    try:
        name = safe_upload_name(file.filename or "")
    except ValueError as e:
        raise HTTPException(400, str(e))
    content = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)   # never read more than the limit + 1 byte
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"The file is bigger than {MAX_UPLOAD_MB} MB.")
    if not content:
        raise HTTPException(400, "The file is empty.")
    try:
        with limits.at_once(user), SPACES.use(user) as space, space.lock:
            return add_file(user, space, name, content)
    except limits.LimitReached as e:
        raise limit_error(e)


def add_file(user, space, name, content):
    """Save and index an uploaded file. Only while holding space.lock."""
    limits.start_upload(user, space, name, len(content))
    path = space.docs / name
    old = path.read_bytes() if path.exists() else None
    replaced = old is not None
    path.write_bytes(content)
    report = space.load()           # indexes only new or changed files
    error = next((e for p, e in report.errors.items() if Path(p).name == name), None)
    if error:
        # Not readable: take it away again (Phase 8.2). It would be in no list, so
        # nobody could delete it. If it replaced a good file, that one comes back.
        if replaced:
            path.write_bytes(old)
        else:
            path.unlink()
        space.load()
        if error.startswith("FileRefused: "):            # too long, too big: its text is for the user
            raise HTTPException(422, error.removeprefix("FileRefused: "))
        # The user gets plain words; the log has the error ("file_failed").
        raise HTTPException(422, "The text of this file could not be read, so it was not added. "
                                 "It may be damaged, or protected with a password.")
    log.event("upload", type=Path(name).suffix.lower(), kb=len(content) // 1024, replaced=replaced,
              chunks=report.chunks_added, seconds=round(report.seconds, 1))
    return {"name": name, "replaced": replaced, "chunks_added": report.chunks_added,
            "total_chunks": report.total_chunks, "seconds": round(report.seconds, 1)}


# ---------------------------------------------------------------- /ask

class AskRequest(BaseModel):
    question: str
    conversation_id: str | None = Field(None, max_length=64)   # None: start a new conversation
    message_id: str | None = Field(None, max_length=64)        # the page sends it, for "Ask again"
    title: str | None = Field(None, max_length=200)            # a name for the chat (None: the question)
    only: list[str] | None = None         # file names or types, as /only in the terminal app
    fresh: bool = False                   # True ("Ask again"): do not use a kept answer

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
    The facts of the error are in the log."""
    log.problem("answer_failed", e, level=logging.ERROR)
    status, message = user_message(e)
    return HTTPException(status, message)


def outcome_of(result):
    """One word for the log: how did this question end?"""
    if result["passages_only"]:
        return "passages"            # Gemini failed: only the best passages
    if result.get("saved"):
        return "kept"                # the kept answer of the same question
    return "not_found" if NOT_FOUND_ANSWER in result["answer"] else "ok"


def logged_answer(request, question, user, stream=None):
    """
    answer_request() with ONE line in the log for each question, also when it
    fails or the user stops it. If it fails because of the server, the user
    sees the id of that line: "Error number 3f9a1c20".
    """
    begin = time.monotonic()
    limits.start_question(user)
    with log.request() as facts, time_limit():
        outcome, level = "error", logging.ERROR
        try:
            log.note(user=user.id[:8])
            result = answer_request(request, question, user, stream)
            outcome, level = outcome_of(result), logging.INFO
            log.note(route=result["route"], sources=len(result["sources"]))
            return result
        except Stopped:
            outcome, level = "stopped", logging.INFO
            raise
        except Exception as e:
            error = e if isinstance(e, HTTPException) else gemini_error(e)
            log.note(status=error.status_code)
            if error.status_code == 400:                 # for example: a filter that matches no file
                outcome, level = "refused", logging.INFO
            if error.status_code >= 500:
                error = HTTPException(error.status_code, f"{error.detail} (Error number {facts['id']})")
            raise error from None
        finally:
            limits.end_question(user, facts.get("calls", 0))
            monitor.question_ended(outcome)
            line = {k: v for k, v in facts.items() if k != "id"}
            log.event("question", level=level, outcome=outcome, seconds=round(time.monotonic() - begin, 1),
                      chars=len(question), **line)


def for_page(result):
    """The parts of a result that the page shows, and the database keeps."""
    return {"answer": result["answer"], "sources": [s for s in result["sources"] if s["cited"]],
            "warnings": result["warnings"], "passages": result["passages_only"], "saved": bool(result.get("saved"))}


def saved_answer(request, question, user, stream=None):
    """answer_and_save() inside the limits of the user (rag/limits.py)."""
    try:
        with limits.at_once(user):
            return answer_and_save(request, question, user, stream)
    except limits.LimitReached as e:
        raise limit_error(e)


def answer_and_save(request, question, user, stream):
    """logged_answer(), and the database gets the question before it and the answer (or the error) after it."""
    request.conversation_id = request.conversation_id or uuid.uuid4().hex
    try:
        attempt = chats.start(user.id, request.conversation_id, request.message_id or uuid.uuid4().hex, question,
                              request.only, request.title)
    except sqlite3.IntegrityError:           # the user left a moment ago
        raise HTTPException(401, "Your session has ended. Start again.")
    try:
        result = logged_answer(request, question, user, stream)
    except Stopped:
        if stream.text:
            chats.finish(attempt, {"answer": stream.text, "sources": [], "warnings": [], "stopped": True})
        else:
            chats.finish(attempt, error="You stopped this answer. Click ↻ to ask again.")
        raise
    except HTTPException as e:
        chats.finish(attempt, error=e.detail)
        raise
    except limits.LimitReached as e:
        chats.finish(attempt, error=str(e))
        raise
    real = result["route"] != "small_talk" and not result["passages_only"]     # only these are turns of the memory
    chats.finish(attempt, for_page(result), complete=(result["understood_as"] or question) if real else None)
    return result


def checked_question(request):
    question = request.question.strip()
    problem = check_question(question) if question else "Write a question."
    if problem:
        raise HTTPException(400, problem)
    return question


def answer_request(request, question, user, stream=None):
    """
    Answer one question from the space of this user: the work of /ask and of /ask/stream. Returns the full
    result as a dict. stream: an AnswerSender, to send the text while it is
    written; the dict at the end is the same with and without it.
    """
    reply = small_talk(question)
    if reply:                    # "hi", "thanks": no Gemini call, no search, not in the memory
        return {"answer": reply, "passages_only": False, "conversation_id": request.conversation_id,
                "understood_as": None, "route": "small_talk", "detail": "", "searched_only": None,
                "sources": [], "warnings": []}

    arrived = time.monotonic()
    with SPACES.use(user) as space, space.lock:
        log.note(waited=round(time.monotonic() - arrived, 1))    # for another question of this user
        conversation_id, conversation = space.conversation(request.conversation_id)
        only = None
        if request.only:
            only, unknown = resolve_files(space.files, request.only)
            if unknown:
                raise HTTPException(400, f"No file or type matches {unknown}.")
        # The same question again in this chat? Then no Gemini call at all.
        if not request.fresh and stands_alone(question):
            if kept := conversation.kept.get(question, only):
                return kept_answer(conversation, question, *kept)
        try:
            standalone = condense(conversation, question, only=only, files=space.files)      # Phase 6.2: follow-ups
            condensed = not memory.last_failed()
            if not request.fresh and condensed:                # "and Mars?" is complete now: look again
                if kept := conversation.kept.get(standalone, only):
                    return kept_answer(conversation, question, *kept)
            sources = memory.files_to_search(question, standalone, space.files, only)
            if stream:
                stream.check()
            answer, results, route, detail = answer_question(space.store, space.tables, standalone,
                                                             sources=sources, files=space.files, stream=stream)
        except Stopped:
            raise
        except Exception as e:   # no API key, no internet, quota used up ...
            passages = passages_answer(space.store, standalone, e, sources)
            if passages is None:
                raise gemini_error(e)
            log.problem("gemini_failed", e)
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
        note = route_note(route, detail)
        result = {
            "answer": answer,
            "passages_only": False,
            "conversation_id": conversation_id,
            "understood_as": standalone if standalone != question else None,
            "route": route,                 # "search", "table", "document" (or "small_talk", above)
            "detail": detail,               # the SQL, or the files read, or why search was used
            "searched_only": [Path(s).name for s in sources] if sources else None,
            "sources": source_list(answer, results),
            "warnings": ([note] if note else []) + warnings_for(answer, results),
        }
        # Keep only a complete, good answer: not a "not found", not a question back to
        # the user (no sources), and not an answer made while Gemini was partly busy.
        if results and NOT_FOUND_ANSWER not in answer and condensed and not note:
            conversation.kept.put(standalone, only, (standalone, results, result))
        return result


def kept_answer(conversation, question, standalone, results, result):
    """A kept answer, as a new result. It is also a new turn of the conversation,
    so a follow-up ("and its size?") points to it."""
    conversation.add(standalone, result["answer"], results)
    return {**result, "saved": True, "understood_as": standalone if standalone != question else None}


@app.post("/ask")
def ask(request: AskRequest, user: User = Depends(current_user)):
    return saved_answer(request, checked_question(request), user)


# ---------------------------------------------------------------- /ask/stream

class Stopped(Exception):
    """The user pressed Stop, or closed the page: nobody waits for this answer."""


class AnswerSender(AnswerPrinter):
    """
    The AnswerPrinter of Phase 6.3 for the web: the same rules about what to
    hold back (a possible "not found"), but each piece goes to send(event)
    and not to the terminal. The events are described at ask_stream().
    """

    def __init__(self, send, stopped):
        self.send, self.stopped = send, stopped     # stopped: a threading.Event
        self.started = False
        self.text = ""                               # what the user has read, for Stop
        super().__init__()

    def check(self):
        if self.stopped.is_set():
            raise Stopped()

    def begin(self, header="", hold_not_found=False):
        self.check()
        if self.started:                 # a second try: the first text is not the answer
            self.send({"type": "clear"})
            self.text = ""
        super().begin(header, hold_not_found)

    def feed(self, piece):
        self.check()                     # leaves the loop over Gemini's pieces, so Gemini stops too
        super().feed(piece)

    def show_first(self, text):
        self.text += text
        self.send({"type": "text", "text": text})

    def show_more(self, piece):
        self.text += piece
        self.send({"type": "text", "text": piece})

    def show_again(self):
        self.text = ""
        self.send({"type": "clear"})
        self.send({"type": "status", "text": "The server was busy. Writing the answer again"})

    def show_end(self):
        pass                             # the "done" event comes next

    def progress(self, message):
        self.check()
        message = message.strip().strip("()")
        self.send({"type": "status", "text": message[:1].upper() + message[1:]})


@app.post("/ask/stream")
async def ask_stream(request: AskRequest, user: User = Depends(current_user)):
    """
    The answer while Gemini writes it. The body is NDJSON: one JSON object on
    each line. The types:
      status  {"text"}      what the app does now (a long document is read in parts)
      text    {"text"}      the next piece of the answer
      clear   {}            forget the text so far: the app tries another way, or once more
      done    {...}         the full result, exactly as POST /ask returns it.
                            It replaces the text so far
      error   {"message"}   no answer; a message for the user
    The last line is always "done" or "error". So the page can trust "done"
    for the sources and warnings, which need the WHOLE answer.

    A wrong question (empty, too long) gets a normal HTTP error, as in /ask.
    Later errors must be an event: the status 200 was already sent.

    How it works: answer_request() is normal (blocking) code, so it runs in a
    thread and puts its events in a queue; this function takes them out and
    sends them. If the browser leaves, `stopped` tells the thread to end at
    the next piece, which also frees the lock for the next question.
    """
    question = checked_question(request)
    loop, events, stopped = asyncio.get_running_loop(), asyncio.Queue(), threading.Event()

    def send(event):
        if not stopped.is_set():
            loop.call_soon_threadsafe(events.put_nowait, event)   # asyncio queues are not thread-safe

    def work():
        try:
            sender = AnswerSender(send, stopped) if streaming_enabled() else None
            send({"type": "done", **saved_answer(request, question, user, sender)})
        except Stopped:
            pass                         # nobody waits; the log has it
        except HTTPException as e:       # logged_answer() makes one of every error
            send({"type": "error", "message": e.detail})
        except Exception as e:           # for example the database: without a last event, the page waits for ever
            log.problem("answer_failed", e, level=logging.ERROR)
            send({"type": "error", "message": "The server had a problem. Ask again."})

    async def lines():
        threading.Thread(target=work, daemon=True).start()
        try:
            while True:
                event = await events.get()
                yield json.dumps(event, ensure_ascii=False) + "\n"
                if event["type"] in ("done", "error"):
                    return
        finally:                         # also runs when the browser closes the connection
            stopped.set()

    # no-store / X-Accel-Buffering: a proxy in front of the server (Phase 8)
    # must not collect the pieces and send them all at the end.
    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------- /chats (Phase 8.4, part 2)

class NewTitle(BaseModel):
    title: str = Field(min_length=1, max_length=chats.MAX_TITLE)


class OldSource(BaseModel):
    n: int
    source: str = Field(max_length=1000)
    text: str = Field("", max_length=20_000)
    cited: bool = True


class OldAnswer(BaseModel):
    answer: str = Field(max_length=100_000)
    sources: list[OldSource] = Field([], max_length=100)
    warnings: list[str] = Field([], max_length=50)
    passages: bool = False
    saved: bool = False


class OldMessage(BaseModel):
    id: str = Field(max_length=64)
    q: str = Field(max_length=20_000)
    only: list[str] | None = Field(None, max_length=200)
    a: OldAnswer | None = None
    error: str | None = Field(None, max_length=2000)


class OldChat(BaseModel):
    id: str = Field(max_length=64)
    title: str = Field(max_length=500)
    msgs: list[OldMessage] = Field(max_length=1000)


class OldChats(BaseModel):
    chats: list[OldChat] = Field(max_length=500)


@app.get("/chats")
def get_chats(user: User = Depends(current_user)):
    """All chats of this user, with their messages."""
    return {"chats": chats.all_of(user.id)}


@app.post("/chats/import")
def import_chats(old: OldChats, user: User = Depends(current_user)):
    """The page sends the chats that it kept in the browser before Phase 8.4, once."""
    chats.bring_in(user.id, old.model_dump()["chats"])
    return {"chats": chats.all_of(user.id)}


@app.patch("/chats/{chat_id}")
def rename_chat(chat_id: str, new: NewTitle, user: User = Depends(current_user)):
    if not chats.rename(user.id, chat_id, new.title):
        raise HTTPException(404, "This chat does not exist.")
    return {"renamed": chat_id}


@app.delete("/chats/{chat_id}")
def delete_chat(chat_id: str, user: User = Depends(current_user)):
    """Delete a chat and its memory."""
    deleted = chats.delete(user.id, chat_id)
    SPACES.forget_chats(user, chat_id)
    return {"deleted": deleted}


@app.delete("/chats")
def delete_all_chats(user: User = Depends(current_user)):
    deleted = chats.delete(user.id)
    SPACES.forget_chats(user)
    return {"deleted": deleted}


# ---------------------------------------------------------------- monitoring (Phase 8.6, rag/monitor.py)

@app.api_route("/health", methods=["GET", "HEAD"])        # an uptime service often sends HEAD
def get_health():
    """For a machine: 200 if everything works, else 503. Public, so only names of parts."""
    parts = monitor.health()
    good = all(v == "ok" for v in parts.values())
    return JSONResponse({"status": "ok" if good else "failing", **parts}, 200 if good else 503,
                        headers={"Cache-Control": "no-store"})


def only_admin(user):
    if not is_admin(user):
        raise HTTPException(404, "Not Found")               # not 403: that would say "there is something here"


@app.get("/stats")
def get_stats(user: User = Depends(current_user)):
    only_admin(user)
    return monitor.stats()


@app.get("/status", include_in_schema=False)
def status_page(user: User = Depends(current_user)):
    only_admin(user)
    return FileResponse(WEB_FOLDER / "status.html")


# ---------------------------------------------------------------- the web page

@app.get("/", include_in_schema=False)
def page():
    return FileResponse(WEB_FOLDER / "index.html")


app.mount("/web", StaticFiles(directory=WEB_FOLDER), name="web")   # app.css, app.js


@app.middleware("http")
async def log_requests(request, call_next):
    """
    Phase 8.2: the other requests. A question has its own line (logged_answer),
    and a page file that loads is not interesting. A refused request, and an
    error that no code expected, get a line. The path is cut to its first part:
    DELETE /files/my_letter.pdf is "DELETE /files".
    """
    begin = time.monotonic()
    path = "/" + request.url.path.strip("/").split("/")[0][:20]
    with log.request() as facts:
        try:
            response = await call_next(request)
        except Exception as e:
            log.problem("request_failed", e, level=logging.ERROR, method=request.method, path=path)
            response = JSONResponse({"detail": f"{BUSY_MESSAGE} (Error number {facts['id']})"}, 500)
        if response.status_code >= 400 and not (path == "/ask" and response.status_code in (429, 500, 502)):   # has its line
            log.event("request", level=logging.WARNING if response.status_code >= 500 else logging.INFO,
                      method=request.method, path=path, status=response.status_code,
                      seconds=round(time.monotonic() - begin, 1))
        return response


API_PAGES = ("/docs", "/redoc", "/openapi.json")
MAX_BODY = {"/upload": (MAX_UPLOAD_MB + 1) * 2**20, "/chats/import": 20 * 2**20}
MAX_OTHER_BODY = 2**20


@app.middleware("http")
async def refuse_early(request, call_next):
    """
    Phase 8.5: what must stop before the app looks at the request.
    The size: FastAPI saves a whole upload on the disk BEFORE upload() runs, so
    its check of the size is too late for a request of 50 GB. The web server
    makes sure that not more bytes come than Content-Length says; a request
    that does not say it ("chunked") is refused. Browsers always say it.
    The API pages are a map of the app: for the owner, not for visitors.
    """
    path = request.url.path
    if config.get("RAG_ACCOUNTS") and path.startswith(API_PAGES):
        return JSONResponse({"detail": "Not Found"}, 404)
    if "transfer-encoding" in request.headers:
        return JSONResponse({"detail": "The request must say its size."}, 411)
    size = request.headers.get("content-length", "0")
    if not size.isdecimal() or int(size) > MAX_BODY.get(path, MAX_OTHER_BODY):
        detail = f"The file is bigger than {MAX_UPLOAD_MB} MB." if path == "/upload" else "The request is too big."
        return JSONResponse({"detail": detail}, 413)
    return await call_next(request)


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
    # 127.0.0.1: only this computer can connect. access_log: it prints whole addresses, and the address
    # after a Google sign-in has a one-time code. Our own log (rag/log.py) never has it.
    uvicorn.run(app, host=config.get("RAG_HOST"), port=config.get("RAG_PORT"), access_log=False)
