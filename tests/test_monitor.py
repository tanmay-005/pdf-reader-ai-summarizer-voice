"""Monitoring: the health address for a machine, and the numbers for the admin only (Phase 8.6)."""

import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone

import pytest
from test_google import google, sign_in  # noqa: F401  (the fixtures)
from test_users import QUESTION, ask, browser, guest, server  # noqa: F401

from conftest import gemini_error
from rag import limits, log, monitor, users

pytestmark = pytest.mark.models


@pytest.fixture(autouse=True)
def fresh():
    monitor._last.clear()
    monitor._kept.clear()


def health(client):
    reply = client.get("/health")
    return reply.status_code, reply.json()


# ---- health

def test_a_healthy_app(server):  # noqa: F811
    assert health(browser()) == (200, {"status": "ok", "database": "ok", "disk": "ok", "answers": "ok"})
    assert browser().head("/health").status_code == 200              # many uptime services send HEAD


def test_a_broken_database_and_a_full_disk(server, monkeypatch):  # noqa: F811
    monkeypatch.setenv("RAG_MIN_FREE_MB", str(10**9))
    assert health(browser())[0] == 503 and health(browser())[1]["disk"] == "failing"

    def broken():
        raise sqlite3.OperationalError("SECRET path")
    monkeypatch.setattr(users, "connect", broken)
    code, parts = health(browser())
    assert code == 503 and parts["database"] == "failing" and "SECRET" not in str(parts)


def test_gemini_down_is_seen_and_forgotten(guest, gemini, monkeypatch):  # noqa: F811
    client = guest()
    gemini.error = gemini_error(503)
    for n in range(monitor.STREAK):
        assert health(client)[0] == 200                              # one failed question is no alarm
        ask(client, fresh=True)
    assert health(client) == (503, {"status": "failing", "database": "ok", "disk": "ok", "answers": "failing"})
    now = time.time()
    monkeypatch.setattr(monitor.time, "time", lambda: now + monitor.STREAK_SECONDS + 1)
    assert health(client)[0] == 200                                  # an old streak says nothing about now
    monkeypatch.undo()


def test_one_good_answer_ends_the_alarm():
    for outcome in ["error"] * 4 + ["passages"]:
        monitor.question_ended(outcome)
    assert monitor.answers_fail()
    for outcome in ("kept", "refused", "stopped"):                   # these say nothing about Gemini
        monitor.question_ended(outcome)
    assert monitor.answers_fail()
    monitor.question_ended("ok")
    assert not monitor.answers_fail()


# ---- who may see the numbers

def test_only_the_admin_sees_the_numbers(google, guest, monkeypatch):  # noqa: F811
    ana, bob, visitor = browser(), browser(), guest()
    sign_in(ana, google)
    sign_in(bob, google, sub="222", email="bob@example.com")

    def allowed(client):
        codes = {client.get(p).status_code for p in ("/stats", "/status")}
        assert len(codes) == 1 and client.get("/me").json()["user"]["admin"] == (codes == {200})
        return codes.pop()
    assert [allowed(c) for c in (ana, bob, visitor)] == [404, 404, 404]     # no admin is set: nobody
    monkeypatch.setenv("RAG_ADMIN_EMAIL", "Ana@Example.com")
    assert [allowed(c) for c in (ana, bob, visitor)] == [200, 404, 404]
    assert browser().get("/stats").status_code == browser().get("/status").status_code == 401


def test_an_address_that_google_did_not_check_is_not_the_admin(google, monkeypatch):  # noqa: F811
    monkeypatch.setenv("RAG_ADMIN_EMAIL", "ana@example.com")
    google.change = {"email_verified": False}
    thief = browser()
    sign_in(thief, google)
    assert thief.get("/me").json()["user"]["name"] == "Google user" and thief.get("/stats").status_code == 404


def test_a_guest_with_the_name_of_the_admin_is_not_the_admin(guest, monkeypatch):  # noqa: F811
    monkeypatch.setenv("RAG_ADMIN_EMAIL", "Guest")
    assert guest().get("/stats").status_code == 404


# ---- the numbers

def write(folder, *events):
    folder.mkdir(exist_ok=True)
    (folder / log.FILE_NAME).write_text("\n".join(
        json.dumps({"time": t.isoformat(), "level": "INFO", "id": "x", **e}) for t, e in events), encoding="utf-8")


def test_the_numbers_are_right(server, tmp_path, monkeypatch):  # noqa: F811
    now = datetime(2026, 12, 25, 20, 0, tzinfo=timezone.utc)                # noon at Google
    monkeypatch.setattr(users, "_now", now.timestamp)
    monkeypatch.setenv("RAG_LOG_FOLDER", str(tmp_path / "logs"))
    q = {"event": "question", "outcome": "ok", "calls": 2}
    yesterday = datetime(2026, 12, 25, 7, 59, tzinfo=timezone.utc)          # one minute before Google's midnight
    write(tmp_path / "logs", (now - timedelta(days=40), {**q, "seconds": 99}), (yesterday, {**q, "seconds": 9}),
          (now, {**q, "seconds": 1}), (now, {**q, "seconds": 3}), (now, {**q, "outcome": "kept", "calls": 0, "seconds": 0}),
          (now, {**q, "outcome": "error", "seconds": 60}), (now, {**q, "outcome": "passages", "seconds": 60}),
          (now, {"event": "limit"}), (now, {"event": "guest"}), (now, {"event": "sign_in", "outcome": "new"}),
          (now, {"event": "sign_in", "outcome": "known"}), (now, {"event": "answer_failed", "level": "ERROR",
                                                                  "error": "KeyError", "where": "api.py:1 ask"}))
    s = monitor.stats()
    assert {k: s["today"][k] for k in ("questions", "failed", "limit", "guest", "accounts")} == {
        "questions": 5, "failed": 2, "limit": 1, "guest": 1, "accounts": 1}
    assert len(s["days"]) == 14 and [d["questions"] for d in s["days"][-2:]] == [1, 5]
    assert s["days"][-1]["seconds"] == 2 and s["days"][-1]["calls"] == 8
    assert s["answer_seconds"] == {"typical": 3, "slow": 9, "answers": 3, "days": 7}
    assert [(p["what"], p["where"]) for p in s["problems"]] == [("KeyError", "api.py:1 ask")]


def test_no_log_yet(server, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("RAG_LOG_FOLDER", str(tmp_path / "nothing"))
    s = monitor.stats()
    assert s["today"]["questions"] == 0 and s["answer_seconds"]["typical"] is None and s["problems"] == []


def test_a_limit_is_in_the_log_also_for_a_stream(guest, gemini, monkeypatch, events):  # noqa: F811
    monkeypatch.setenv("RAG_GUEST_QUESTIONS", "1")
    client = guest()
    ask(client)
    before = len(events("limit"))
    client.post("/ask/stream", json={"question": QUESTION}).read()
    assert len(events("limit")) == before + 1 and events("limit")[-1]["what"] == "questions"


def test_nothing_private_in_the_numbers(google, gemini, monkeypatch):  # noqa: F811
    monkeypatch.setenv("RAG_ADMIN_EMAIL", "ana@example.com")
    ana, bob = browser(), browser()
    sign_in(ana, google)
    sign_in(bob, google, sub="222", email="bob@example.com")
    bob.post("/upload", files={"file": ("SECRETfile.txt", b"SECRETtext about Titan.")})
    gemini.error = gemini_error(400, "SECRETanswer", "INVALID_ARGUMENT")
    ask(bob, "What is the SECRETquestion?")
    monitor._kept.clear()
    text = ana.get("/stats").text
    assert "SECRET" not in text and "bob@" not in text and limits.today() in text


def test_the_terminal_view(server, capsys):  # noqa: F811
    monitor.main()
    assert "Today:" in capsys.readouterr().out
