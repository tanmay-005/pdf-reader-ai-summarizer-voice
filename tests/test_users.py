"""Accounts: nobody reaches the documents or chats of another user (Phase 8.4)."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import SAMPLES
from fastapi.testclient import TestClient

from rag import api, reader, spaces, users

pytestmark = pytest.mark.models
OPEN_TO_ALL = {"/", "/health", "/me", "/guest", "/login/google", "/login/google/callback"}                 # every other address needs a user
SECRET = b"The Zorblax probe weighs 77 kg and flies to Titan."
QUESTION = "How much does the Zorblax probe weigh?"


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    """The server with RAG_ACCOUNTS=on, and its own folder for the users."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("RAG_ACCOUNTS", "on")
        patch.setenv("RAG_USERS_FOLDER", str(tmp_path_factory.mktemp("users")))
        patch.setenv("RAG_GUESTS_PER_ADDRESS", "1000")       # all tests come from one address (test_limits.py has the real one)
        patch.setenv("RAG_MIN_FREE_MB", "1")
        patch.setattr(api, "SPACES", spaces.Spaces())
        with TestClient(api.app, raise_server_exceptions=False):
            yield


def browser():
    return TestClient(api.app, raise_server_exceptions=False)


@pytest.fixture
def guest(server):
    """guest() = a new browser that clicked "Try as guest"."""
    def new():
        client = browser()
        assert client.post("/guest").status_code == 200
        client.id = users.user_of(client.cookies[api.COOKIE]).id
        return client
    return new


def upload(client, name="secret.txt", content=SECRET):
    assert client.post("/upload", files={"file": (name, content)}).status_code == 200


def names(client):
    return {f["name"] for f in client.get("/files").json()["files"]}


def ask(client, question=QUESTION, **more):
    return client.post("/ask", json={"question": question, **more})


# ---- the door

def test_every_address_needs_a_user():
    """Also a NEW address that somebody adds later and forgets to protect."""
    for route in api.app.routes:
        if hasattr(route, "dependant") and route.path not in OPEN_TO_ALL:
            assert api.current_user in [d.call for d in route.dependant.dependencies], route.path


def test_without_a_cookie_nothing_opens(server, gemini):
    stranger = browser()
    assert stranger.get("/me").json()["user"] is None
    for cookie in (None, "wrong", "' OR 1=1 --"):
        if cookie:
            stranger.cookies.set(api.COOKIE, cookie)
        assert stranger.get("/files").status_code == 401
        assert ask(stranger).status_code == 401
        assert stranger.post("/ask/stream", json={"question": QUESTION}).status_code == 401
        assert stranger.post("/upload", files={"file": ("a.txt", b"x")}).status_code == 401
        assert stranger.delete("/files/sun.html").status_code == 401
        assert stranger.get("/chats").status_code == 401
        assert stranger.delete("/chats").status_code == stranger.delete("/chats/a").status_code == 401
        assert stranger.post("/leave").status_code == 401
    assert gemini.calls == []


def test_the_cookie_is_safe(server):
    header = browser().post("/guest").headers["set-cookie"].lower()
    assert "httponly" in header and "samesite=lax" in header
    secure = TestClient(api.app, base_url="https://testserver").post("/guest").headers["set-cookie"].lower()
    assert "secure" in secure


def test_the_token_is_not_in_the_database(guest):
    token = guest().cookies[api.COOKIE]
    files = [p.read_bytes() for p in users.folder().glob("app.db*")]
    assert files and not any(token.encode() in content for content in files)


# ---- a new guest

def test_a_guest_can_ask_at_once(server, gemini, monkeypatch):
    def not_again(path):
        raise AssertionError("the sample files were read again")
    monkeypatch.setattr("rag.vector_store.load_file", not_again)
    monkeypatch.setattr(reader.READER, "load", not_again)
    client = browser()
    client.post("/guest")
    assert names(client) == set(SAMPLES)                     # exactly the public files, nothing else of data/
    reply = ask(client, "How far is the James Webb Space Telescope from Earth?").json()
    assert "telescopes.docx" in reply["sources"][0]["source"]


def test_a_second_click_does_not_make_a_second_guest(guest):
    client = guest()
    key = client.get("/me").json()["user"]["key"]
    assert client.post("/guest").json()["key"] == key


# ---- user A and user B

def test_b_cannot_see_ask_or_delete_what_a_has(guest, gemini):
    a, b = guest(), guest()
    upload(a)
    upload(a, "salaries.csv", b"person,salary\nAnna,5000\nBen,4000\n")
    assert "secret.txt" in names(a) and names(b) == set(SAMPLES)
    assert "secret.txt" in ask(a).json()["sources"][0]["source"]

    gemini.prompts.clear()
    reply = ask(b).json()
    assert not any("secret" in s["source"] for s in reply["sources"])
    assert not any("77 kg" in p or "salaries" in p or "secret.txt" in p for p in gemini.prompts)   # nothing went to Gemini
    assert ask(b, only=["secret.txt"]).status_code == 400
    assert b.delete("/files/secret.txt").status_code == 404
    for path in (f"../{a.id}/docs/secret.txt", f"..%2F{a.id}%2Fdocs%2Fsecret.txt"):
        assert b.delete(f"/files/{path}").status_code in (400, 404, 405)
    assert "secret.txt" in names(a)


def test_b_cannot_use_the_tables_of_a(guest, gemini):
    a, b = guest(), guest()
    upload(a, "salaries.csv", b"person,salary\nAnna,5000\nBen,4000\n")
    gemini.route = ("table", "SELECT salary FROM salaries WHERE person = 'Anna'")
    assert ask(a, "What does Anna earn?").json()["route"] == "table"
    assert ask(b, "What does Anna earn?").json()["route"] == "search"
    assert "5000" not in gemini.prompts[-1]


def test_b_cannot_continue_or_delete_a_chat_of_a(guest, gemini):
    a, b = guest(), guest()
    upload(a)
    ask(a, conversation_id="chat-1")
    gemini.calls.clear()
    reply = ask(b, conversation_id="chat-1").json()          # the same id, and the same question
    assert "saved" not in reply and "answer" in gemini.calls
    b.delete("/chats/chat-1")
    b.delete("/chats")
    gemini.calls.clear()
    assert ask(a, conversation_id="chat-1").json()["saved"] and gemini.calls == []


def test_a_file_with_the_same_name_does_not_replace_the_other(guest):
    a, b = guest(), guest()
    upload(a, "notes.txt", b"Notes of A about Titan.")
    upload(b, "notes.txt", b"Notes of B about Europa.")
    assert (spaces.Spaces.folder(a.id) / "docs" / "notes.txt").read_bytes() == b"Notes of A about Titan."


# ---- at the same time

def test_a_long_question_of_a_does_not_stop_b(guest, gemini):
    a, b = guest(), guest()
    names(a)
    lock = api.SPACES.open[a.id].lock
    with ThreadPoolExecutor(1) as pool, lock:                # A is busy. (This order: a failure must not wait forever)
        assert pool.submit(ask, b).result(timeout=20).status_code == 200


def test_many_questions_at_the_same_time_do_not_mix(guest, gemini):
    clients = [guest() for _ in range(4)]
    for n, client in enumerate(clients):
        upload(client, f"file{n}.txt", f"The Zorblax probe number {n} weighs {n}77 kg.".encode())
    start = threading.Barrier(len(clients))

    def work(n):
        start.wait()
        return [ask(clients[n], QUESTION, fresh=True) for _ in range(5)]
    with ThreadPoolExecutor(len(clients)) as pool:
        for n, replies in enumerate(pool.map(work, range(len(clients)))):
            for reply in replies:
                assert reply.status_code == 200
                assert f"file{n}.txt" in reply.json()["sources"][0]["source"]


# ---- the end of a guest

def test_leave_deletes_everything_now(guest):
    client = guest()
    upload(client)
    token, folder = client.cookies[api.COOKIE], spaces.Spaces.folder(client.id)
    assert folder.exists() and client.post("/leave").status_code == 200
    assert not folder.exists() and client.id not in users.all_ids()
    thief = browser()
    thief.cookies.set(api.COOKIE, token)                     # an old copy of the cookie
    assert thief.get("/files").status_code == 401


def test_a_guest_who_does_not_come_back_is_deleted(guest, monkeypatch):
    away, active = guest(), guest()
    upload(away)
    now = users._now()
    monkeypatch.setattr(users, "_now", lambda: now + 23 * 3600)
    assert active.get("/files").status_code == 200           # this use starts the 24 hours again
    monkeypatch.setattr(users, "_now", lambda: now + 25 * 3600)
    assert away.get("/files").status_code == 401             # at once, also before the clean-up
    api.SPACES.clean_up()
    assert not spaces.Spaces.folder(away.id).exists()
    assert spaces.Spaces.folder(active.id).exists() and active.get("/files").status_code == 200


def test_the_files_wait_until_the_last_question_ends(guest):
    client = guest()
    user, folder = users.User(client.id, "guest", "Guest"), spaces.Spaces.folder(client.id)
    with api.SPACES.use(user):
        client.post("/leave")
        assert folder.exists()
    assert api.SPACES.clean_up() >= 1 and not folder.exists()


def test_a_closed_space_opens_again(guest, monkeypatch):
    monkeypatch.setenv("RAG_OPEN_SPACES", "1")
    a, b = guest(), guest()
    upload(a)
    names(b)
    assert a.id not in api.SPACES.open                       # closed, to free memory
    assert "secret.txt" in names(a)
