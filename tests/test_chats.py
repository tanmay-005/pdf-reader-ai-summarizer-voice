"""The chats are in the database: they stay after a restart, and each user has only their own (Phase 8.4)."""

import json
import sqlite3
import threading

import pytest
from test_users import QUESTION, ask, browser, guest, server, upload  # noqa: F401  (the fixtures)

from rag import api, chats, users

pytestmark = pytest.mark.models


def saved(client):
    return client.get("/chats").json()["chats"]


def restart():
    """A new server process has an empty memory, but the same files."""
    api.SPACES.close()


def test_a_question_and_its_answer_are_saved(guest, gemini):
    a = guest()
    ask(a, conversation_id="c1", message_id="m1", title="Probe", only=["sun.html"])
    ask(a, "How hot is the Sun?", conversation_id="c1", message_id="m2")
    restart()
    [chat] = saved(a)
    assert (chat["id"], chat["title"], [m["id"] for m in chat["msgs"]]) == ("c1", "Probe", ["m1", "m2"])
    first = chat["msgs"][0]
    assert first["q"] == QUESTION and first["only"] == ["sun.html"] and first["error"] is None
    assert first["a"]["answer"].startswith("The answer") and first["a"]["sources"][0]["cited"]


def test_the_newest_chat_is_first(guest, gemini):
    a = guest()
    for n in "123":
        ask(a, conversation_id=n)
    assert [c["id"] for c in saved(a)] == ["3", "2", "1"]


def test_ask_again_replaces_the_answer_and_keeps_the_place(guest, gemini):
    a = guest()
    ask(a, conversation_id="c", message_id="m1")
    ask(a, conversation_id="c", message_id="m2")
    gemini.answer = "A better answer [1]."
    ask(a, conversation_id="c", message_id="m1", fresh=True)
    msgs = saved(a)[0]["msgs"]
    assert [m["id"] for m in msgs] == ["m1", "m2"] and "better" in msgs[0]["a"]["answer"]


def test_an_old_try_cannot_overwrite_a_new_one(guest):
    a = guest()
    old = chats.start(a.id, "c", "m", "Q?")
    new = chats.start(a.id, "c", "m", "Q?")
    chats.finish(new, {"answer": "new", "sources": []})
    chats.finish(old, {"answer": "old", "sources": []})
    assert saved(a)[0]["msgs"][0]["a"]["answer"] == "new"


def test_an_error_is_saved(guest, gemini):
    a = guest()
    assert ask(a, conversation_id="c", only=["nothing.pdf"]).status_code == 400
    assert "nothing.pdf" in saved(a)[0]["msgs"][0]["error"]


def test_stop_keeps_what_the_user_has_read(guest, gemini):
    a = guest()
    user, gone = users.User(a.id, "guest", "Guest"), threading.Event()
    gemini.answer = "The probe weighs 77 kg and it is very fast. " * 20

    def send(event):
        if event["type"] == "text":
            gone.set()                                       # the user presses Stop at the first words
    with pytest.raises(api.Stopped):
        api.saved_answer(api.AskRequest(question=QUESTION, conversation_id="c"), QUESTION, user,
                         api.AnswerSender(send, gone))
    answer = saved(a)[0]["msgs"][0]["a"]
    assert answer["stopped"] and answer["answer"] and len(answer["answer"]) < len(gemini.answer)
    assert chats.turns(a.id, "c", 3) == []                   # half an answer is not a memory


def test_follow_up_questions_work_after_a_restart(guest, gemini):
    a, b = guest(), guest()
    upload(a)
    ask(a, conversation_id="c")
    restart()
    gemini.prompts.clear()
    ask(a, "And how big is it?", conversation_id="c")
    assert "complete" in gemini.calls and QUESTION in gemini.prompts[0] and "secret.txt" in gemini.prompts[0]
    gemini.calls.clear()
    ask(b, "And how big is it?", conversation_id="c")        # the same chat id, another user: no memory
    assert "complete" not in gemini.calls


def test_b_cannot_read_rename_or_delete_the_chats_of_a(guest, gemini):
    a, b = guest(), guest()
    ask(a, conversation_id="c", title="Mine")
    assert saved(b) == []
    assert b.patch("/chats/c", json={"title": "Hacked"}).status_code == 404
    assert b.delete("/chats/c").json()["deleted"] == b.delete("/chats").json()["deleted"] == 0
    ask(b, conversation_id="c", title="Other")
    assert [c["title"] for c in saved(a)] == ["Mine"] and len(saved(a)[0]["msgs"]) == 1


def test_rename_and_delete(guest, gemini):
    a = guest()
    for n in "123":
        ask(a, conversation_id=n)
    assert a.patch("/chats/1", json={"title": "New name"}).status_code == 200
    assert saved(a)[-1]["title"] == "New name"
    a.delete("/chats/1")
    gemini.calls.clear()
    ask(a, "And how big is it?", conversation_id="1")        # its memory is gone too
    assert "complete" not in gemini.calls
    a.delete("/chats")
    assert saved(a) == [] and not api.SPACES.open[a.id].conversations


def test_a_deleted_chat_does_not_come_back(guest):
    """The user deletes a chat while its answer is written."""
    a = guest()
    attempt = chats.start(a.id, "c", "m", "Q?")
    a.delete("/chats/c")
    chats.finish(attempt, {"answer": "late", "sources": []})
    assert saved(a) == []


def test_old_chats_of_the_browser_come_in_once(guest):
    a = guest()
    source = {"n": 1, "source": "sun.html", "cited": True, "text": "Hot."}
    old = {"chats": [{"id": "new", "title": "Second", "cid": "x", "msgs": []},
                     {"id": "old", "title": "First", "cid": None, "msgs": [
                         {"id": "m1", "q": "Hot?", "only": [], "a": {"answer": "Yes [1].", "sources": [source],
                                                                     "warnings": [], "passages": False}, "error": None},
                         {"id": "m2", "q": "Why?", "a": None, "error": "No answer."}]}]}
    for _ in range(2):
        reply = a.post("/chats/import", json=old)
        assert reply.status_code == 200 and [c["title"] for c in reply.json()["chats"]] == ["Second", "First"]
    msgs = saved(a)[1]["msgs"]
    assert msgs[0]["a"]["sources"] == [source] and msgs[1]["error"] == "No answer."
    assert a.post("/chats/import", json={"chats": [{"id": "x" * 65, "title": "", "msgs": []}]}).status_code == 422


def test_leave_deletes_the_chats(guest, gemini):
    a = guest()
    ask(a, "How heavy is the SECRETPROBE?", conversation_id="c")
    a.post("/leave")
    assert chats.all_of(a.id) == []
    db = users.connect()
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()
    assert b"SECRETPROBE" not in (users.folder() / "app.db").read_bytes()     # really gone, not only marked


def test_a_broken_database_gives_a_message(guest, gemini, monkeypatch):
    a = guest()

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("disk is full")
    monkeypatch.setattr(chats, "start", broken)
    lines = a.post("/ask/stream", json={"question": QUESTION}).text.splitlines()
    assert json.loads(lines[-1])["type"] == "error" and "disk" not in lines[-1]
