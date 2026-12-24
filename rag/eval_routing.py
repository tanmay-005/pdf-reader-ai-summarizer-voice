"""
PHASE 5.2: EVALUATE THE ROUTER
==============================

Does the router send each question the right way? 67 questions: the 54 of
eval/sample_questions.json and the 13 of eval/table_questions.json.

The expected route comes from a fixed rule, not from new labels:
  "table"   every table question (t01-t12) and the comparison questions
            whose answer is in a CSV/Excel file (q16, q17): search cannot
            do these
  "search"  questions whose answer is NOT in a CSV/Excel file (text, PDF,
            Word, slides, HTML, JSON, image): the tables cannot answer them
  "either"  one-fact look-ups in a CSV/Excel file ("How many moons does Mars
            have?"), out-of-scope questions and t13: both ways give the
            same answer, so both are correct

Only "table" and "search" questions are scored. One Gemini call per question.

    python -m rag.eval_routing                # print every decision
    python -m rag.eval_routing --save NAME    # eval/results/NAME.json
"""

import argparse
import json
import time
from pathlib import Path

from rag.eval_tables import TABLE_QUESTIONS, with_retry
from rag.evaluation import DEFAULT_EVAL_FILE, load_eval_documents, load_eval_set
from rag.router import choose_route
from rag.table_qa import TableDB

TABLE_FILES = (".csv", ".xlsx")


def expected_route(item):
    if item["id"].startswith("t"):
        return "either" if item.get("not_found") else "table"
    in_table = [s for s in item["sources"] if s.split(",")[0].lower().endswith(TABLE_FILES)]
    if not item["sources"] or (in_table and item["category"] != "comparison"):
        return "either"
    return "table" if in_table else "search"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", help="save to eval/results/NAME.json")
    args = parser.parse_args()

    tables = TableDB("data", only=load_eval_documents())
    items = load_eval_set(DEFAULT_EVAL_FILE) + json.loads(Path(TABLE_QUESTIONS).read_text(encoding="utf-8"))
    rows = []
    for item in items:
        for attempt in range(3):   # Phase 5.3: a failed router call is "search": not a real decision
            reply = with_retry(choose_route, tables, item["question"])
            route, detail = ("search", reply) if isinstance(reply, str) else reply
            if not str(detail).startswith("router failed"):
                break
            time.sleep(20)
        expected = expected_route(item)
        ok = None if expected == "either" else route == expected
        rows.append({"id": item["id"], "question": item["question"], "expected": expected,
                     "route": route, "detail": detail, "correct": ok})
        mark = {True: "OK ", False: "BAD", None: " - "}[ok]
        print(f"{mark} {item['id']:<4} expected {expected:<6} got {route:<6} {item['question'][:55]}"
              + (f"\n          {detail}" if route == "table" or ok is False else ""))

    scored = [r for r in rows if r["correct"] is not None]
    summary = {
        "scored": len(scored),
        "correct": sum(r["correct"] for r in scored),
        "table_expected": sum(r["expected"] == "table" for r in rows),
        "table_found": sum(r["expected"] == "table" and r["route"] == "table" for r in rows),
        "search_expected": sum(r["expected"] == "search" for r in rows),
        "search_kept": sum(r["expected"] == "search" and r["route"] == "search" for r in rows),
        "either_to_table": sum(r["expected"] == "either" and r["route"] == "table" for r in rows),
        "either_total": sum(r["expected"] == "either" for r in rows),
    }
    print(f"\nRouting: {summary['correct']}/{summary['scored']} correct "
          f"(table questions sent to tables {summary['table_found']}/{summary['table_expected']}, "
          f"text questions kept on search {summary['search_kept']}/{summary['search_expected']}; "
          f"'either' sent to tables {summary['either_to_table']}/{summary['either_total']})")
    if args.save:
        path = Path("eval/results") / f"{args.save}.json"
        path.write_text(json.dumps({"summary": summary, "questions": rows}, indent=2, ensure_ascii=False),
                        encoding="utf-8")
        print(f"Saved to {path}")


if __name__ == "__main__":
    main()
