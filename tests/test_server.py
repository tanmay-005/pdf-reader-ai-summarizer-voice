"""The web server from outside: questions, files, errors, and what the log says about them."""

import json
import threading
from pathlib import Path

import pytest
from conftest import gemini_error

from rag import api
from rag.generator import NOT_FOUND_ANSWER

pytestmark = pytest.mark.models
QUESTION = "How far is the James Webb Space Telescope from Earth?"


@pytest.fixture
def ask(web, gemini):
    def ask(question=QUESTION, **more):
        return web.post("/ask", json={"question": question, **more})
    return ask


def stream(web, question=QUESTION, **more):
    lines = web.post("/ask/stream", json={"question": question, **more}).text.splitlines()
    return [json.loads(line) for line in lines]


# ---- questions

def test_an_answer_has_its_sources(ask, gemini):
    gemini.answer = "About 1.5 million kilometres [1]."
    reply = ask().json()
    assert reply["answer"] == gemini.answer and reply["route"] == "search" and gemini.calls == ["route", "answer"]
    assert "telescopes.docx" in reply["sources"][0]["source"] and reply["sources"][0]["cited"]
    assert not reply["sources"][1]["cited"]
    assert "1.5 million" in gemini.prompts[-1]                      # the found text was given to Gemini


def test_a_table_question(ask, gemini):
    gemini.route = ("table", "SELECT avg(mass_kg) FROM probe_catalog WHERE target = 'Io'")
    reply = ask("What is the average mass of the probes that go to Io?").json()
    assert reply["route"] == "table" and "1320.83" in gemini.prompts[-1] and "1320.8333" not in gemini.prompts[-1]


@pytest.mark.parametrize("sql", ["DROP TABLE planets", "SELECT nothing FROM planets", "SELECT * FROM planets WHERE moons = -1"])
def test_bad_sql_or_no_rows_falls_back_to_search(ask, gemini, sql):
    gemini.route = ("table", sql)
    reply = ask()
    assert reply.status_code == 200 and reply.json()["route"] == "search"


def test_a_whole_document(ask, gemini):
    gemini.route = ("document", "sun.html")
    reply = ask("Summarize sun.html").json()
    assert reply["route"] == "document" and "yellow dwarf" in gemini.prompts[-1]
    assert all("sun.html" in s["source"] for s in reply["sources"])


def test_only_the_chosen_files_are_searched(ask):
    reply = ask(only=["planets.csv"]).json()
    assert reply["sources"] and all(s["source"].startswith("planets.csv") for s in reply["sources"])
    assert ask(only=["nothing.pdf"]).status_code == 400


def test_the_same_question_again_costs_no_call(ask, gemini):
    first = ask(conversation_id="again").json()
    gemini.calls.clear()
    second = ask(QUESTION.lower(), conversation_id="again").json()
    assert gemini.calls == [] and second["saved"] and second["answer"] == first["answer"]
    ask(conversation_id="again", fresh=True)                        # the "Ask again" button
    assert "answer" in gemini.calls


def test_two_chats_do_not_mix(ask, gemini):
    ask(conversation_id="chat-a")
    gemini.calls.clear()
    ask("And how big is it?", conversation_id="chat-b")
    assert "complete" not in gemini.calls                           # chat b knows nothing of chat a
    ask("And how big is it?", conversation_id="chat-a")
    assert "complete" in gemini.calls


def test_small_talk_needs_no_gemini(web):
    assert web.post("/ask", json={"question": "hi"}).json()["route"] == "small_talk"


@pytest.mark.parametrize("question", ["", "   ", "x" * 2001])
def test_a_wrong_question_is_refused(web, question):
    assert web.post("/ask", json={"question": question}).status_code == 400


# ---- the answer while it is written

def test_the_pieces_together_are_the_answer(web, gemini):
    gemini.answer = "About 1.5 million kilometres [1]."
    events = stream(web)
    assert [e["type"] for e in events][-1] == "done"
    assert "".join(e["text"] for e in events if e["type"] == "text").strip() == events[-1]["answer"] == gemini.answer


def test_not_found_is_not_shown_word_by_word(web, gemini):
    gemini.answer = NOT_FOUND_ANSWER
    assert len([e for e in stream(web) if e["type"] == "text"]) == 1


# ---- errors: what the user sees, and what the log says

def test_gemini_busy_gives_the_passages(ask, gemini, events):
    gemini.error = gemini_error(503)
    reply = ask().json()
    assert reply["passages_only"] and "telescopes.docx" in reply["sources"][0]["source"]
    line = events("question")[-1]
    assert (line["outcome"], line["calls"]) == ("passages", 6)       # 3 tries for the router, 3 for the answer
    assert events("router_failed")[-1]["id"] == events("gemini_retry")[-1]["id"] == line["id"]


@pytest.mark.parametrize("streamed", [False, True])
def test_the_user_gets_an_error_number_that_the_log_knows(web, gemini, events, streamed):
    gemini.error = gemini_error(400, "API key not valid", "INVALID_ARGUMENT")
    message = stream(web)[-1]["message"] if streamed else web.post("/ask", json={"question": QUESTION}).json()["detail"]
    line = events("question")[-1]
    assert line["outcome"] == "error" and line["level"] == "ERROR" and line["id"] in message and "key" in message


def test_a_fault_in_our_code_is_an_error_with_its_place(ask, gemini, events):
    gemini.answer_error = KeyError("x")
    ask()
    line = events("gemini_failed")[-1]
    assert line["level"] == "ERROR" and line["error"] == "KeyError" and "generate_text" in line["where"]


def test_an_error_that_nobody_expected(web, events, monkeypatch):
    monkeypatch.setattr(api.SPACES.open["owner"], "store", None)
    reply = web.get("/files")
    assert reply.status_code == 500 and events("request_failed")[-1]["id"] in reply.json()["detail"]
    assert "Traceback" not in reply.text and "NoneType" not in reply.text


def test_stop(web, gemini, events):
    stopped = threading.Event()
    sender = api.AnswerSender(lambda event: None, stopped)
    stopped.set()
    with pytest.raises(api.Stopped):
        api.logged_answer(api.AskRequest(question=QUESTION), QUESTION, api.users.OWNER, sender)
    assert events("question")[-1]["outcome"] == "stopped" and "answer" not in gemini.calls
    assert not api.SPACES.open["owner"].lock.locked()                               # the next question can start


# ---- files

@pytest.mark.parametrize("name, saved", [("report.pdf", "report.pdf"), ("../../secret.txt", "secret.txt"),
                                         ("C:\\Windows\\x.pdf", "x.pdf")])
def test_an_upload_never_leaves_its_folder(name, saved):
    assert api.safe_upload_name(name) == saved


@pytest.mark.parametrize("name", ["", "..", ".env", "../.env", "virus.exe", "noext", "a:b.txt", "x" * 200 + ".txt"])
def test_a_bad_file_name_is_refused(name):
    with pytest.raises(ValueError):
        api.safe_upload_name(name)


def test_upload_ask_delete(web, gemini):
    text = b"The Zorblax probe weighs 77 kg and flies to Titan."
    assert web.post("/upload", files={"file": ("zorblax.txt", text)}).json()["chunks_added"] == 1
    reply = web.post("/ask", json={"question": "How much does the Zorblax probe weigh?"}).json()
    assert "zorblax.txt" in reply["sources"][0]["source"]
    assert web.delete("/files/zorblax.txt").status_code == 200
    assert not (web.docs / "zorblax.txt").exists()
    reply = web.post("/ask", json={"question": "How much does the Zorblax probe weigh?"}).json()
    assert not any("zorblax" in s["source"] for s in reply["sources"])


def test_a_damaged_file_is_taken_away_and_the_old_one_comes_back(web):
    reply = web.post("/upload", files={"file": ("broken.pdf", b"%PDF-1.4 broken")})
    assert reply.status_code == 422 and "damaged" in reply.json()["detail"] and not (web.docs / "broken.pdf").exists()
    good = (web.docs / "telescopes.docx").read_bytes()
    assert web.post("/upload", files={"file": ("telescopes.docx", b"broken")}).status_code == 422
    assert (web.docs / "telescopes.docx").read_bytes() == good
    assert next(f for f in web.get("/files").json()["files"] if f["name"] == "telescopes.docx")["chunks"] > 1


def test_upload_limits(web, monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_MB", 1)
    assert web.get("/files").json()["max_upload_mb"] == 1
    assert web.post("/upload", files={"file": ("big.txt", b"a" * 1_100_000)}).status_code == 413
    assert web.post("/upload", files={"file": ("empty.txt", b"")}).status_code == 400
    assert not (web.docs / "big.txt").exists()


def test_only_a_listed_file_can_be_deleted(web):
    outside = web.docs.parent / "outside.txt"
    outside.write_text("keep me")
    for name in ("outside.txt", "..%2Foutside.txt", "%2E%2E%5Coutside.txt"):
        assert web.delete(f"/files/{name}").status_code in (400, 404, 405)
    assert outside.exists()


# ---- the page and the browser's rules

def test_the_page_loads_nothing_from_other_sites(web):
    reply = web.get("/")
    assert reply.status_code == 200 and "DocTalkie" in reply.text
    assert "default-src 'self'" in reply.headers["Content-Security-Policy"]
    assert 'src="http' not in reply.text and 'rel="stylesheet" href="http' not in reply.text


# ---- privacy

def test_no_private_text_is_in_the_log(web, gemini, events, capsys):
    """The word SECRET is in the question, answer, file, file name, SQL and error. It must not be in the log."""
    web.post("/upload", files={"file": ("SECRETname.txt", b"The SECRETword of the probe is 42.")})
    question = "What is the SECRETquestion?"
    gemini.answer = "It is the SECRETanswer [1]."
    web.post("/ask", json={"question": question, "conversation_id": "p"})
    web.post("/ask", json={"question": "And SECRETagain?", "conversation_id": "p"})
    gemini.route = ("table", "SELECT SECRETcolumn FROM planets")
    web.post("/ask", json={"question": question})
    gemini.error = gemini_error(400, "bad input: SECRETerror", "INVALID_ARGUMENT")
    stream(web, question)
    gemini.error = None
    gemini.answer_error = ValueError("SECRETvalue")
    web.post("/ask", json={"question": question})
    web.post("/ask", json={"question": question, "only": ["SECRETfilter"]})
    web.post("/upload", files={"file": ("SECRETbroken.pdf", b"SECRETbytes")})
    web.delete("/files/SECRETname.txt")
    web.delete("/files/SECRETmissing.txt")
    log_text = (web.docs.parent / "logs" / "app.log").read_text(encoding="utf-8")
    assert len(events("question")) >= 6 and "SECRET" not in log_text
    assert "SECRET" not in capsys.readouterr().out                  # the screen of the server
    assert Path(web.docs / "SECRETbroken.pdf").exists() is False


def test_without_accounts_there_are_no_guests(web):
    assert web.post("/guest").status_code == 404
    assert web.get("/me").json()["user"]["kind"] == "owner"


def test_the_owner_has_no_limits(web, ask, monkeypatch):
    for name in ("RAG_GUEST_QUESTIONS", "RAG_USER_QUESTIONS", "RAG_DAY_CALLS"):
        monkeypatch.setenv(name, "1")
    assert [ask(fresh=True).status_code for _ in range(4)] == [200] * 4
    assert web.get("/limits").json() == {} and web.get("/docs").status_code == 200


def test_the_owner_sees_the_status_page(web):
    assert web.get("/me").json()["user"]["admin"] and web.get("/stats").json()["today"]["calls_limit"] is None
    page = web.get("/status")
    assert page.status_code == 200 and "status.js" in page.text and "style=" not in page.text      # CSP: no inline style


# ---- ticking another file in the same chat (fault of 2026-12-27)

def test_another_ticked_file_gives_another_answer(web, ask, gemini):
    gemini.route = ("document", "missions.json")
    first = ask("What is this file about?", only=["missions.json"]).json()
    assert first["searched_only"] == ["missions.json"]
    chat = first["conversation_id"]
    for name in ("sun.html", "telescopes.docx"):
        gemini.complete = f"What is {name} about?"
        reply = ask("What is this file about?", only=[name], conversation_id=chat).json()
        assert reply["searched_only"] == [name] and not reply.get("saved")
        assert f'Chosen files: ["{name}"]' in gemini.prompts[-3]


def test_the_rewriter_cannot_choose_another_file(web, ask, gemini):
    gemini.route = ("document", "missions.json")
    chat = ask("What is this file about?", only=["missions.json"]).json()["conversation_id"]
    gemini.complete = "What is missions.json about?"                  # the fault: the file of the old answer
    reply = ask("What is this file about?", only=["sun.html"], conversation_id=chat).json()
    assert reply["searched_only"] == ["sun.html"] and reply["understood_as"] is None
    assert all("missions.json" not in p for p in gemini.prompts[-2:])     # the router and the answer


def test_a_typed_file_name_is_stronger_than_the_tick(web, ask, gemini):
    chat = ask("How hot is the Sun?").json()["conversation_id"]
    gemini.complete = "What does missions.json say about Juno?"
    reply = ask("What does missions.json say about Juno?", only=["sun.html"], conversation_id=chat).json()
    assert reply["searched_only"] == ["missions.json"]


def test_without_a_tick_a_follow_up_stays_in_its_file(web, ask, gemini):
    chat = ask("What does missions.json say about Juno?").json()["conversation_id"]
    gemini.complete = "What does missions.json say about Voyager 1?"
    reply = ask("And about Voyager 1?", conversation_id=chat).json()
    assert reply["searched_only"] == ["missions.json"] and "Chosen files" not in gemini.prompts[-3]


# ---- Gemini stops in the middle of an answer (found in the log of 2026-12-27)

def test_the_page_gets_the_answer_after_a_stop_in_the_middle(web, gemini, monkeypatch, events):
    whole, stops = gemini.generate_content_stream, [True]

    def breaks_once(**request):
        for piece in whole(**request):
            yield piece
            if stops:
                stops.pop()
                raise gemini_error(503)
    monkeypatch.setattr(gemini, "generate_content_stream", breaks_once, raising=False)
    gemini.answer = "Mars has 2 moons [1]."
    sent = stream(web)
    kinds = [e["type"] for e in sent]
    assert "clear" in kinds and kinds[-1] == "done" and sent[-1]["answer"] == gemini.answer
    text = ""
    for e in sent:
        text = "" if e["type"] == "clear" else text + e.get("text", "") * (e["type"] == "text")
    assert text.strip() == gemini.answer                                       # nothing twice
    assert gemini.calls.count("answer") == 2 and gemini.calls.count("route") == 1     # only the last call again
    assert events("gemini_retry")[-1]["middle"] and events("question")[-1]["outcome"] == "ok"
