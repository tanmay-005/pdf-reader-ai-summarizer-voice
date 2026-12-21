"""
LONG-DOCUMENT TEST, PART 2: ANSWERS
===================================

rag/eval_long.py measures the SEARCH on long documents. This file measures what
the user reads: the final ANSWER. It takes the app's whole path:

    follow-up?  -> rewrite the question (rag/memory.py)
    router      -> search / whole document / tables (rag/router.py)
    answer      -> Gemini, with sources
    judge       -> Gemini compares it with our answer key (rag/eval_answers.py)

The user has chosen the document (like /only), so only that file is searched.

10 questions per format, taken by a fixed random seed from eval/long_questions/:
2 fact, 2 number, 1 each of paraphrase, trap, two_sections, summary,
out_of_scope and follow_up. The files of a format take turns.

For each question we also store `found`: was the evidence in the sources? So a
wrong answer shows where the error is:
    found = no    the search missed it  (or the router took the wrong way)
    found = yes   Gemini had the text and still answered wrong

Not graded: faithfulness of whole-document answers. The judge would have to read
the whole document again; rag/eval_documents.py measures that on short ones.

Cost: about 3 Gemini calls per question (router, answer, judge), more for a long
summary. The result is saved after every question: run the same command again to
go on after the daily limit. A failed call stops the test; it is never counted
as a wrong answer.

Run it:   python -m rag.eval_long_answers --save long_answers
          python -m rag.eval_long_answers --save x --ids sb01 lm05
"""

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from rag import memory
from rag.eval_answers import POINTS, is_refusal, judge
from rag.eval_documents import QuotaUsedUp, check_quota
from rag.eval_long import (DATA_FOLDER, DB_FOLDER, RESULTS_FOLDER, TEXT_FORMATS, load_questions,
                           phrase_groups, score)
from rag.pipeline import answer_question
from rag.retriever import format_source, list_files, resolve_files
from rag.router import ROUTER_FAILED
from rag.table_qa import TableDB
from rag.vector_store import sync_index

PER_FORMAT = {"fact": 2, "number": 2, "paraphrase": 1, "trap": 1, "two_sections": 1,
              "summary": 1, "out_of_scope": 1, "follow_up": 1}
SEED = 2026
WAITS = (20, 60, 120)     # seconds, when Google is busy


def choose_questions(questions):
    """The fixed sample: PER_FORMAT for each format, from the file used least so far."""
    picker, chosen = random.Random(SEED), []
    for fmt in TEXT_FORMATS:
        used = Counter()
        for kind, wanted in PER_FORMAT.items():
            pool = [q for q in questions if q["format"] == fmt and q["type"] == kind]
            picker.shuffle(pool)
            for _ in range(wanted):
                pool.sort(key=lambda q: used[q["file"]])     # stable: the random order stays
                q = pool.pop(0)
                used[q["file"]] += 1
                chosen.append(q)
    return chosen


def patiently(fn, *args, **kwargs):
    """Wait and try again when Google is busy. At the daily limit, or after the last try: stop."""
    for wait in WAITS + (None,):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if "PerDay" in str(e):
                raise QuotaUsedUp("The free daily limit is used up. Run the same command again later.")
            if wait is None:
                raise
            print(f"   ({type(e).__name__}: {str(e)[:80]}; waiting {wait} s)", flush=True)
            time.sleep(wait)


def full_question(q, by_id):
    """A follow-up needs the turn before it. We use the answer key as that turn's
    answer, so an error there does not count twice."""
    if not q.get("follows"):
        return q["question"]
    before = by_id[q["follows"]]
    conversation = memory.Conversation()
    conversation.add(before["question"], before["answer"])

    def rewrite():
        question = memory.condense(conversation, q["question"])
        if memory.last_failed:                # condense() hides the error from the user
            check_quota_now()
            raise RuntimeError("the question was not rewritten")
        return question
    return patiently(rewrite)


def check_quota_now():
    from rag.eval_answers import current_model
    check_quota(current_model())


def grade(store, tables, q, by_id):
    question = full_question(q, by_id)
    sources, _ = resolve_files(list_files(store), [q["file"]])

    def answer():
        reply = answer_question(store, tables, question, sources=sources)
        if str(reply[3]).startswith(ROUTER_FAILED):       # the app would go on with a plain search
            check_quota_now()
            raise RuntimeError(reply[3])
        return reply
    text, results, route, detail = patiently(answer)

    groups = phrase_groups(q)
    row = {"id": q["id"], "format": q["format"], "type": q["type"], "file": q["file"],
           "question": q["question"], "expected": q["answer"], "answer": text, "route": route,
           "refused": is_refusal(text), "found": score(results, groups) is not None if groups else None,
           "sources": [format_source(r.metadata) for r in results] if route != "document" else detail}
    if question != q["question"]:
        row["asked_as"] = question
    nothing_there = q["type"] == "out_of_scope"
    if row["refused"]:
        row.update(correctness="correct" if nothing_there else "incorrect", faithfulness=None, reason="Refused.")
        return row
    expected = q["answer"] if not nothing_there else "The document does not contain this. The system should have refused."
    whole = route == "document"
    verdict = patiently(judge, question, expected, [] if whole else results, text)
    row.update(correctness="incorrect" if nothing_there else verdict.correctness, reason=verdict.reason,
               faithfulness=None if whole else verdict.faithfulness,
               unsupported_claims=[] if whole else verdict.unsupported_claims)
    return row


def summarise(rows):
    def line(group):
        judged = [r for r in group if r["faithfulness"]]
        return {"n": len(group), "correct": sum(r["correctness"] == "correct" for r in group),
                "partial": sum(r["correctness"] == "partial" for r in group),
                "score": round(sum(POINTS[r["correctness"]] for r in group) / len(group), 3),
                "faithful": f"{sum(r['faithfulness'] == 'faithful' for r in judged)}/{len(judged)}"}
    groups = {"all": {"all": rows}, "format": defaultdict(list), "type": defaultdict(list), "found": defaultdict(list)}
    for r in rows:
        for key in ("format", "type", "found"):
            groups[key][str(r[key])].append(r)
    return {key: {name: line(g) for name, g in group.items()} for key, group in groups.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", required=True, help="eval/results/NAME.json; an unfinished run goes on from it")
    parser.add_argument("--ids", nargs="+", help="only these questions, instead of the sample of 60")
    args = parser.parse_args()

    questions = load_questions()
    by_id = {q["id"]: q for q in questions}
    chosen = [by_id[i] for i in args.ids] if args.ids else choose_questions(questions)
    path = RESULTS_FOLDER / f"{args.save}.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["questions"] if path.exists() else []
    done = {r["id"] for r in rows}

    store, _ = sync_index(DATA_FOLDER, DB_FOLDER)
    tables = TableDB(DATA_FOLDER)
    for q in chosen:
        if q["id"] in done:
            continue
        try:
            row = grade(store, tables, q, by_id)
        except QuotaUsedUp as e:
            print(f"\nStopped after {len(rows)} of {len(chosen)}: {e}")
            break
        rows.append(row)
        path.write_text(json.dumps({"summary": summarise(rows), "questions": rows}, indent=2, ensure_ascii=False),
                        encoding="utf-8")
        print(f"{row['correctness']:<9} {row['id']} {row['type']:<12} {row['route']:<8} "
              f"found={row['found']} {row['faithfulness'] or '-'} | {row['question'][:70]}", flush=True)

    for key, group in summarise(rows).items():
        print(f"\nby {key}:")
        for name, s in group.items():
            print(f"  {name:<14} {s['n']:>3}   correct {s['correct']:>3}   partial {s['partial']:>2}   "
                  f"score {s['score']:.0%}   faithful {s['faithful']}")


if __name__ == "__main__":
    main()
