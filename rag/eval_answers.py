"""
PHASE 1.3: GRADING ANSWERS (LLM-AS-A-JUDGE)
===========================================

Goal: run every answer-key question through the WHOLE pipeline (retrieve +
generate) and grade the final answers.

    question --ask()--> answer --+--> rule check (refusals, no LLM needed)
                                 |
                                 +--> judge LLM  --> correctness + faithfulness

Two grades per answer:

    correctness    does it match the answer key?
                     correct / partial / incorrect
    faithfulness   is every claim backed by the SOURCES it was given?
                     faithful / unfaithful
                   (an answer can be correct but unfaithful: right fact,
                    but from the LLM's own memory instead of the documents.
                    That is a hidden hallucination risk.)

Why an LLM as the judge? Answers are free text: "Mars has 2 moons",
"2 moons [1]" and "Mars has two moons, Phobos and Deimos" are all correct,
so exact string comparison fails. Another LLM call can judge MEANING.

Rule of thumb: use plain code when the check is mechanical, an LLM only when
it needs understanding. Refusals are mechanical (the pipeline replies with a
fixed sentence), so they are graded by code; everything else by the judge.

Cost: one generate call per question + one judge call per non-refusal answer
(about 38 calls for 20 questions). Uses the Gemini key in .env.

Run it:   python -m rag.eval_answers
          python -m rag.eval_answers --ids q07,q16      (just some questions)
          python -m rag.eval_answers --save baseline    (writes eval/results/answers_baseline.json)
          python -m rag.eval_answers --check-judge      (test the judge itself on planted answers)
          python -m rag.eval_answers --model gemini-3.5-flash-lite   (use another model)
          python -m rag.eval_answers --file eval/form_questions.json --save form
                    (form requests: "in simple language", "exactly 3 bullets", "in Hindi" ...)

Free-tier quota: each model has its own daily request limit (for
gemini-3.8-flash only 20 per day), and a full run needs about 37 calls. If the
quota runs out, the run stops with a clear message instead of a traceback.
"""

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Literal

from google.genai import errors, types
from pydantic import BaseModel

from rag.eval_retrieval import RESULTS_FOLDER, score_question
from rag.evaluation import DEFAULT_EVAL_FILE, load_eval_set, load_eval_store, validate_eval_set
from rag.generator import DEFAULT_MODEL, NOT_FOUND_ANSWER, format_sources, get_client
from rag.pipeline import MIN_SCORE, TOP_K, ask
from rag.retriever import format_source, search

POINTS = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}

JUDGE_INSTRUCTION = """You are a strict grader for a question-answering system.
You get: a question, the expected answer from an answer key, the sources the
system was given, and the system's answer. Grade two things independently.

correctness (compare with the EXPECTED answer, not with the sources):
- Key facts = the parts of the expected answer that directly answer the
  question. Background details in the expected answer (dates, places) that
  the question did not ask for are optional.
- "correct": contains the key facts. Extra details, different wording and
  citation markers like [1] are fine.
- "partial": some key facts are right but others are missing or wrong.
- "incorrect": the key facts are wrong or missing.

faithfulness (compare with the SOURCES only, ignore the expected answer
and ignore what you know about the world):
- Split the answer into individual claims: every name, number, date and fact.
- For each claim, look for it in the sources. Put every claim that is NOT
  written in the sources into unsupported_claims. A claim that is true in
  the real world but missing from the sources IS unsupported (for example,
  a full date when the sources only give the year, or names the sources
  never mention).
- Allowed: using common knowledge only to CONNECT the question's words to
  the sources (for example "India" for a mission the sources say ISRO
  launched, since ISRO is India's space agency). That is not a new fact.
- "faithful" only if unsupported_claims is empty, otherwise "unfaithful".

Fill the fields in order: claims, unsupported_claims, reason, then the grades."""


class Verdict(BaseModel):
    """The judge must reply in exactly this shape (structured output)."""
    claims: list[str]               # every fact the answer states
    unsupported_claims: list[str]   # the ones NOT found in the sources
    reason: str
    correctness: Literal["correct", "partial", "incorrect"]
    faithfulness: Literal["faithful", "unfaithful"]


def is_refusal(answer):
    """True if the pipeline gave its fixed 'not found' reply."""
    normalize = lambda s: s.lower().replace("’", "'")   # curly apostrophe -> straight
    return normalize(NOT_FOUND_ANSWER).rstrip(".") in normalize(answer)


def judge(question, expected, results, answer, model=None):
    """
    Ask the judge LLM to grade one answer. Returns a Verdict:
        Verdict(reason="States 2 moons, matching the key and source [1].",
                correctness="correct", faithfulness="faithful")
    """
    prompt = (
        f"Question: {question}\n\n"
        f"Expected answer: {expected}\n\n"
        f"{format_sources(results)}\n\n"
        f"System's answer: {answer}"
    )
    response = get_client().models.generate_content(
        model=model or current_model(),
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=JUDGE_INSTRUCTION,
            temperature=0.0,                       # grading should be repeatable
            response_mime_type="application/json",  # force JSON...
            response_schema=Verdict,                # ...in exactly this shape
        ),
    )
    return response.parsed


# Test the tester: planted answers whose correct grades we KNOW.
# (question id, planted answer, expected correctness, expected faithfulness)
JUDGE_CHECKS = [
    ("q07", "Mars has 2 moons [1].", "correct", "faithful"),
    ("q07", "Mars has 2 moons, Phobos and Deimos [1].", "correct", "unfaithful"),  # names not in data
    ("q07", "Mars has 5 moons [1].", "incorrect", "unfaithful"),
    ("q18", "Juno went to Jupiter [1].", "partial", "faithful"),                   # misses Voyager 1
    ("q11", "Voyager 1 launched on September 5, 1977 [1].", "correct", "unfaithful"),  # data has only the year
    ("q11", "Voyager 1 was launched in 1977 [1].", "correct", "faithful"),
    ("q12", "India sent Chandrayaan-3 to the Moon [1].", "correct", "faithful"),  # ISRO = India is allowed
    ("q12", "India sent Chandrayaan-2 to the Moon [1].", "incorrect", "unfaithful"),
]


def current_model():
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL)


def is_quota_error(e):
    """429 = we used up our free-tier allowance (per minute or per day) for this model."""
    return isinstance(e, errors.ClientError) and e.code == 429


def quota_message():
    return (f"\nStopped: Gemini quota used up for model '{current_model()}'.\n"
            "The free tier limits requests per minute AND per day, separately for each model.\n"
            "Wait (the error says how long), or run with another model, e.g.:\n"
            "    python -m rag.eval_answers --model gemini-3.5-flash-lite")


def check_judge(store, eval_set):
    """Grade the planted answers and count how often the judge agrees with us."""
    key = {q["id"]: q for q in eval_set}
    agreed = 0
    for n, (qid, planted, want_c, want_f) in enumerate(JUDGE_CHECKS):
        q = key[qid]
        results = search(store, q["question"], k=TOP_K, min_score=MIN_SCORE)
        try:
            v = judge(q["question"], q["answer"], results, planted)
        except errors.ClientError as e:
            if not is_quota_error(e):
                raise
            print(quota_message())
            print(f"\nJudge agreed on {agreed}/{n} planted answers checked before stopping.")
            return
        ok = (v.correctness, v.faithfulness) == (want_c, want_f)
        agreed += ok
        print(f"{'OK ' if ok else 'BAD'} {qid} \"{planted}\"")
        print(f"     expected {want_c}/{want_f}, judge said {v.correctness}/{v.faithfulness}"
              + (f"  (not in sources: {'; '.join(v.unsupported_claims)})" if v.unsupported_claims else ""))
    print(f"\nJudge agreed on {agreed}/{len(JUDGE_CHECKS)} planted answers.")


def grade_question(store, item, k=TOP_K, min_score=MIN_SCORE):
    """Run one question through the pipeline and grade the answer."""
    answer, results = ask(store, item["question"], k=k, min_score=min_score)
    sources = []
    for r in results:
        if format_source(r.metadata) not in sources:
            sources.append(format_source(r.metadata))

    row = {
        "id": item["id"],
        "category": item["category"],
        "question": item["question"],
        "expected": item["answer"],
        "answer": answer,
        "retrieved": sources,
        "retrieval_hit": score_question(item, sources)["hit"],   # None for out_of_scope
        "refused": is_refusal(answer),
    }
    out_of_scope = item["match"] == "none"

    row["form"] = item.get("form", {}).get("type")
    row["form_ok"] = None if row["refused"] else check_form(answer, item.get("form"))
    if row["refused"]:
        # Mechanical: no judge needed. Refusing is right only when the answer
        # isn't in the documents. Saying nothing can't be unfaithful.
        row.update(graded_by="rule", faithfulness="faithful", unsupported_claims=[],
                   correctness="correct" if out_of_scope else "incorrect",
                   reason="Refused." + ("" if out_of_scope else " The answer was in the documents."))
        return row

    expected = item["answer"] if not out_of_scope else (
        "The documents do not contain this. The system should have refused.")
    verdict = judge(item["question"], expected, results, answer)
    row.update(graded_by="judge", reason=verdict.reason,
               unsupported_claims=verdict.unsupported_claims,
               correctness=verdict.correctness, faithfulness=verdict.faithfulness)
    if out_of_scope:
        row["correctness"] = "incorrect"   # it answered something it should have refused
    return row


def summarize(rows):
    """Overall and per-category scores."""
    def average(group):
        claims = [r for r in group if not r["refused"]]   # answers that state facts
        return {
            "questions": len(group),
            "score": sum(POINTS[r["correctness"]] for r in group) / len(group),
            "correct": sum(r["correctness"] == "correct" for r in group),
            "partial": sum(r["correctness"] == "partial" for r in group),
            "faithful": sum(r["faithfulness"] == "faithful" for r in claims),
            "with_claims": len(claims),
        }

    categories = sorted({r["category"] for r in rows})
    return {
        "overall": average(rows),
        "by_category": {c: average([r for r in rows if r["category"] == c]) for c in categories},
        "refusals": {
            # out of scope = no expected answer (the out_of_scope category, and f11 in the form set)
            "out_of_scope_refused": sum(r["refused"] for r in rows if r["expected"] is None),
            "out_of_scope_total": sum(r["expected"] is None for r in rows),
            "wrongly_refused": sum(r["refused"] for r in rows if r["expected"] is not None),
        },
        "form": {
            "checked": sum(r.get("form_ok") is not None for r in rows),
            "ok": sum(r.get("form_ok") is True for r in rows),
        },
    }


# --- Form requests (2026-12-20): did the answer take the form that was asked for? ---
# Code checks what it can count; "simple language" has no count, so only the
# judge's faithfulness grade shows whether the plainer words added facts.
BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")
CITE = re.compile(r"\s*\[\d+(?:\s*[,\u2013-]\s*\d+)*\]")
DEVANAGARI = re.compile(r"[\u0900-\u097F]")


def check_form(answer, form):
    """True / False when code can check the requested form; None when it
    cannot ("simple") or when there is no form."""
    if not form:
        return None
    text = CITE.sub("", answer).strip()
    kind, n = form["type"], form.get("n")
    if kind == "bullets":
        return sum(bool(BULLET.match(line)) for line in text.splitlines()) == n
    if kind == "max_words":
        return len(text.split()) <= n
    if kind == "sentences":
        return len(re.findall(r"[.!?\u0964](?:\s|$)", text + " ")) <= n
    if kind == "table":
        rows = [line for line in text.splitlines() if line.strip().startswith("|")]
        return len(rows) >= 3 and any(set(line.replace("|", "").strip()) <= set("-: ") for line in rows)
    if kind == "language" and form.get("lang") == "hi":
        letters = [c for c in text if c.isalpha()]
        return bool(letters) and sum(bool(DEVANAGARI.match(c)) for c in letters) / len(letters) >= 0.5
    return None


BUSY_WAITS = (30, 60, 120)   # seconds


def grade_patiently(store, item):
    """grade_question(), but a busy Google server (500/503/504) gets more time:
    the SDK tries only 3 times in about 6 seconds. The app must answer the
    user quickly; a test run can wait, and one 503 at question 43 of 54 would
    otherwise lose the whole run (seen 2026-12-17)."""
    for wait in BUSY_WAITS + (None,):
        try:
            return grade_question(store, item)
        except errors.ServerError as e:
            if wait is None:
                raise
            print(f"   (Google is busy: {e.code}. Waiting {wait} s, then trying this question again)", flush=True)
            time.sleep(wait)


def print_report(rows, summary):
    print(f"\n{'id':<4} {'category':<13} {'retr':<5} {'correct':<10} {'faithful':<11} by")
    for r in rows:
        retr = {True: "hit", False: "MISS", None: "-"}[r["retrieval_hit"]]
        form = {True: "  form ok", False: "  FORM WRONG", None: ""}[r.get("form_ok")]
        print(f"{r['id']:<4} {r['category']:<13} {retr:<5} {r['correctness']:<10} {r['faithfulness']:<11} {r['graded_by']}{form}")

    print(f"\n{'category':<13} {'n':>3} {'score':>6} {'correct':>8} {'partial':>8} {'faithful':>9}")
    groups = list(summary["by_category"].items()) + [("OVERALL", summary["overall"])]
    for name, s in groups:
        faithful = f"{s['faithful']}/{s['with_claims']}" if s["with_claims"] else "-"
        print(f"{name:<13} {s['questions']:>3} {s['score']:>6.0%} {s['correct']:>8} {s['partial']:>8} {faithful:>9}")

    ref = summary["refusals"]
    print(f"\nOut-of-scope questions refused: {ref['out_of_scope_refused']}/{ref['out_of_scope_total']}"
          f"   In-scope questions wrongly refused: {ref['wrongly_refused']}")

    if summary["form"]["checked"]:
        print(f"Form requests checked by code: {summary['form']['ok']}/{summary['form']['checked']} in the requested form")

    problems = [r for r in rows if r["correctness"] != "correct" or r["faithfulness"] != "faithful"
                or r.get("form_ok") is False]
    if problems:
        print("\nAnswers that lost points:")
        for r in problems:
            print(f"  {r['id']} \"{r['question']}\"")
            print(f"      expected  {r['expected']}")
            print(f"      answer    {r['answer']}")
            print(f"      grade     {r['correctness']}, {r['faithfulness']}: {r['reason']}")
            if r["unsupported_claims"]:
                print(f"      not in sources: {'; '.join(r['unsupported_claims'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grade the pipeline's answers with an LLM judge.")
    parser.add_argument("--ids", help="comma-separated question ids, e.g. q07,q16 (default: all)")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds to wait between questions (rate limits)")
    parser.add_argument("--save", metavar="NAME", help=f"also save to {RESULTS_FOLDER}/answers_NAME.json")
    parser.add_argument("--check-judge", action="store_true", help="only test the judge on planted answers")
    parser.add_argument("--model", help="Gemini model for answering AND judging (default: GEMINI_MODEL in .env)")
    parser.add_argument("--file", default=DEFAULT_EVAL_FILE, help=f"the questions (default: {DEFAULT_EVAL_FILE})")
    args = parser.parse_args()

    if args.model:
        os.environ["GEMINI_MODEL"] = args.model   # generate_answer() and judge() both read this
    print(f"Model: {current_model()}")

    store = load_eval_store()   # fixed documents only (eval/documents.txt)
    eval_set = load_eval_set(args.file)
    problems = validate_eval_set(eval_set, store)
    if problems:
        raise SystemExit("The answer key has problems; run python -m rag.evaluation")
    if args.check_judge:
        check_judge(store, eval_set)
        raise SystemExit(0)
    if args.ids:
        wanted = set(args.ids.split(","))
        eval_set = [q for q in eval_set if q["id"] in wanted]

    rows = []
    stopped_early = False
    for n, item in enumerate(eval_set, start=1):
        print(f"[{n}/{len(eval_set)}] {item['id']} {item['question']}", flush=True)
        try:
            rows.append(grade_patiently(store, item))
        except errors.ClientError as e:
            if not is_quota_error(e):
                raise
            print(quota_message())
            stopped_early = True
            break
        if args.delay and n < len(eval_set):
            time.sleep(args.delay)

    if rows:
        if stopped_early:
            print(f"\nPartial results ({len(rows)}/{len(eval_set)} questions). Not saved: a partial run isn't a fair score.")
        summary = summarize(rows)
        print_report(rows, summary)

    if args.save and rows and not stopped_early:
        path = Path(RESULTS_FOLDER) / f"answers_{args.save}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        report = {"settings": {"k": TOP_K, "min_score": MIN_SCORE, "eval_file": args.file,
                               "model": current_model()},
                  "summary": summary, "questions": rows}
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved to {path}")
