"""One visitor cannot use up the Gemini calls, the disk or the computer (Phase 8.5)."""

import io
import json
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from test_users import QUESTION, ask, browser, guest, names, server, upload  # noqa: F401  (the fixtures)

from rag import api, config, limits, loaders, reader, users

pytestmark = pytest.mark.models


@pytest.fixture(autouse=True)
def new_day(server):  # noqa: F811
    db = users.connect()
    with db:
        db.execute("DELETE FROM usage")
    db.close()
    limits._addresses.clear()


def send(client, name, content):
    return client.post("/upload", files={"file": (name, content)})


def left(client):
    return client.get("/limits").json()["questions"]


# ---- questions

def test_a_guest_has_a_number_of_questions(guest, gemini, monkeypatch):  # noqa: F811
    monkeypatch.setenv("RAG_GUEST_QUESTIONS", "2")
    a, b = guest(), guest()
    assert ask(a).status_code == ask(a).status_code == 200
    gemini.calls.clear()
    reply = ask(a)
    assert reply.status_code == 429 and "2 questions" in reply.json()["detail"] and "hour" in reply.json()["detail"]
    event = json.loads(a.post("/ask/stream", json={"question": QUESTION}).text.splitlines()[-1])
    assert event["type"] == "error" and "2 questions" in event["message"]
    assert gemini.calls == [] and ask(b).status_code == 200              # B has questions of their own
    now = users._now()
    monkeypatch.setattr(users, "_now", lambda: now + 23.9 * 3600)
    a.get("/files")
    monkeypatch.setattr(limits, "today", lambda: "2999-01-01")
    assert ask(a).status_code == 200                                     # the next day


def test_what_needs_no_gemini_is_free(guest, gemini):  # noqa: F811
    a = guest()
    ask(a, "hi")
    assert left(a)["used"] == 0
    ask(a, conversation_id="c")
    ask(a, conversation_id="c")                                          # the kept answer
    assert left(a) == {"used": 1, "limit": 15}


def test_a_question_with_many_calls_costs_more(guest):  # noqa: F811
    user = users.User(guest().id, "guest", "")
    for calls, cost in ((1, 1), (3, 1), (4, 2), (13, 5)):
        before = limits.used(user.id, "questions")
        limits.start_question(user)
        limits.end_question(user, calls)
        assert limits.used(user.id, "questions") - before == cost
    assert limits.used(limits.EVERYBODY, "calls") == 21


def test_a_failed_question_still_counts_its_calls(guest, gemini):  # noqa: F811
    from conftest import gemini_error
    a = guest()
    gemini.error = gemini_error(400, "bad", "INVALID_ARGUMENT")
    ask(a)
    assert limits.used(limits.EVERYBODY, "calls") >= 1 and left(a)["used"] >= 1


def test_all_together_stay_below_the_limit_of_google(guest, gemini, monkeypatch):  # noqa: F811
    monkeypatch.setenv("RAG_DAY_CALLS", "2")
    a, b = guest(), guest()
    ask(a)
    gemini.calls.clear()
    reply = ask(b)
    assert reply.status_code == 429 and "all visitors" in reply.json()["detail"] and gemini.calls == []


def test_many_questions_at_the_same_moment_cannot_pass_the_limit(guest, monkeypatch):  # noqa: F811
    monkeypatch.setenv("RAG_GUEST_QUESTIONS", "5")
    user = users.User(guest().id, "guest", "")

    def one(_):
        try:
            limits.start_question(user)
            return 1
        except limits.LimitReached:
            return 0
    with ThreadPoolExecutor(20) as pool:
        assert sum(pool.map(one, range(40))) == 5


def test_a_user_cannot_block_all_threads(guest, gemini):  # noqa: F811
    a, b = guest(), guest()
    names(a)
    with ThreadPoolExecutor(8) as pool, api.SPACES.open[a.id].lock:      # the first question takes long
        waiting = [pool.submit(ask, a) for _ in range(8)]
        time.sleep(1)
        refused = [w.result().status_code for w in waiting if w.done()]
        assert refused == [429] * (8 - limits.AT_ONCE) and ask(b).status_code == 200
    assert [w.result().status_code for w in waiting].count(200) == limits.AT_ONCE
    assert not limits._working and ask(a).status_code == 200


def test_a_new_account_does_not_give_new_questions(server):  # noqa: F811
    from rag.google_login import Person
    first = users.new_google_user(Person("999", "x"))
    limits.start_question(first)
    api.SPACES.delete(first.id)
    second = users.new_google_user(Person("999", "x"))
    assert limits.used(limits._key(second), "questions") == 1
    assert "999" not in limits._key(second)                              # only a hash is saved
    api.SPACES.delete(second.id)


# ---- guests

def test_one_address_cannot_make_many_guests(server, monkeypatch):  # noqa: F811
    monkeypatch.setenv("RAG_GUESTS_PER_ADDRESS", "2")
    assert [browser().post("/guest").status_code for _ in range(3)] == [200, 200, 429]
    limits.start_guest("203.0.113.9")                                    # another address


def test_an_ipv6_home_is_one_address():
    assert limits.network("2001:db8:1:2::5") == limits.network("2001:db8:1:2:ffff::1") != limits.network("2001:db8:1:3::5")
    assert limits.network("::ffff:203.0.113.9") == "203.0.113.9"


def test_all_new_guests_together_have_a_limit(server, monkeypatch):  # noqa: F811
    monkeypatch.setenv("RAG_DAY_GUESTS", "1")
    assert [browser().post("/guest").status_code for _ in range(2)] == [200, 429]


# ---- files

def test_number_size_and_uploads_have_limits(guest, monkeypatch):  # noqa: F811
    a = guest()
    monkeypatch.setenv("RAG_USER_FILES", "12")
    upload(a, "one.txt", b"Text about Titan.")
    reply = send(a, "two.txt", b"More text.")
    assert reply.status_code == 429 and "12 files" in reply.json()["detail"] and "two.txt" not in names(a)
    upload(a, "one.txt", b"A new version.")                              # the same name is not one more file
    monkeypatch.setenv("RAG_USER_MB", "1")
    assert "MB" in send(a, "one.txt", b"x" * 2**20).json()["detail"]
    monkeypatch.setenv("RAG_USER_UPLOADS", "2")
    assert "today" in send(a, "one.txt", b"Third time.").json()["detail"]
    assert a.get("/limits").json()["files"] == {"used": 12, "limit": 12}


def test_a_full_disk_stops_uploads_and_guests(guest, monkeypatch):  # noqa: F811
    a = guest()
    monkeypatch.setenv("RAG_MIN_FREE_MB", str(10**9))
    assert send(a, "one.txt", b"Text.").status_code == browser().post("/guest").status_code == 429


def test_a_huge_request_is_refused_before_it_is_read(guest):  # noqa: F811
    a = guest()
    for path, size in (("/upload", 22 * 2**20), ("/ask", 2 * 2**20)):
        reply = a.post(path, content=b"", headers={"content-length": str(size)})
        assert reply.status_code == 413
    assert a.post("/upload", content=iter([b"x"])).status_code == 411    # a request that does not say its size


def zipped(megabytes):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
        with z.open("word/document.xml", "w", force_zip64=True) as f:
            for _ in range(megabytes):
                f.write(bytes(2**20))
    return data.getvalue()


def test_a_zip_bomb_is_refused(guest):  # noqa: F811
    bomb = zipped(reader.MAX_UNPACKED_MB + 1)
    assert len(bomb) < 2**20
    reply = send(guest(), "bomb.docx", bomb)
    assert reply.status_code == 422 and "unpacked" in reply.json()["detail"]


def test_too_much_text_is_refused(guest, monkeypatch):  # noqa: F811
    monkeypatch.setattr(reader, "MAX_TEXT_CHARS", 100)
    a = guest()
    assert "too much text" in send(a, "long.txt", b"Many words here. " * 20).json()["detail"]
    assert "long.txt" not in names(a)


# ---- the reader process

def test_the_reader_gives_the_same_as_load_file(server):  # noqa: F811
    for name in ("space_report.pdf", "space_data.xlsx", "asteroid_belt.png", "sun.html"):
        path = str(Path("data") / name)
        assert reader.READER.load(path) == loaders.load_file(path)


def test_a_file_that_takes_too_long_is_stopped(guest, monkeypatch):  # noqa: F811
    a, new_reader = guest(), reader.Reader()
    monkeypatch.setattr(reader, "READER", new_reader)
    monkeypatch.setenv("RAG_FILE_SECONDS", "5")
    new_reader.warm_up()
    old = new_reader.process
    # A worker that never answers: it gets no path, because its input goes to nowhere.
    real, old.stdin = old.stdin, io.BytesIO()
    emergency = threading.Timer(20, old.kill)                            # a fault must fail here, not wait for ever
    emergency.start()
    start = time.monotonic()
    reply = send(a, "slow.txt", b"Text.")
    assert reply.status_code == 422 and "too long" in reply.json()["detail"] and time.monotonic() - start < 15
    emergency.cancel()
    real.close()
    assert old.poll() is not None and "slow.txt" not in names(a)
    upload(a, "good.txt", b"Text about Titan.")                          # a new worker
    assert "good.txt" in names(a)
    new_reader.close()


def test_a_crash_of_the_reader_does_not_stop_the_server(guest):  # noqa: F811
    a = guest()
    reader.READER.warm_up()
    reader.READER.process.kill()
    upload(a, "good.txt", b"Text about Titan.")
    assert "good.txt" in names(a)


def test_the_reader_has_no_secrets(monkeypatch):
    seen = {}

    def popen(*args, env, **kwargs):
        seen.update(env)
        raise OSError
    monkeypatch.setenv("GEMINI_API_KEY", "secret-1")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "secret-2")
    monkeypatch.setattr(reader.subprocess, "Popen", popen)
    with pytest.raises(OSError):
        reader.Reader().warm_up()
    assert seen and not any(str(v).startswith("secret-") for v in seen.values())
    assert seen["GEMINI_API_KEY"] == seen["GOOGLE_CLIENT_SECRET"] == ""  # empty, not missing: else .env gives them


# ---- the rest

def test_visitors_do_not_see_the_api_pages(server):  # noqa: F811
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert browser().get(path).status_code == 404


def test_the_day_is_the_day_of_google(monkeypatch):
    monkeypatch.setattr(users, "_now", lambda: 1798185540)               # 2026-12-25 07:59 UTC = 23:59 on the 24th there
    assert limits.today() == "2026-12-24" and limits.hours_left() == 1
    monkeypatch.setattr(users, "_now", lambda: 1798185660)
    assert limits.today() == "2026-12-25" and limits.hours_left() == 24
