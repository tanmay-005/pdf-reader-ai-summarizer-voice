"""
PHASE 5.1: EVALUATE TABLE QUESTIONS
===================================

eval/table_questions.json holds questions that need a COMPARISON, a COUNT,
a SUM or an AVERAGE over table rows. Each has the words the answer must
contain (computed from the files), e.g. "Which probe is the heaviest?" ->
["Probe-31", "1844"]. A question with "not_found": true must be refused.

Grading is a simple, repeatable check (no LLM judge): every must_contain
word appears in the answer (case ignored) and the answer is not a refusal.

    python -m rag.eval_tables                 # text-to-SQL (Phase 5.1)
    python -m rag.eval_tables --compare       # also the normal search pipeline
    python -m rag.eval_tables --routed        # Phase 5.2: through the router, as the app does
    python -m rag.eval_tables --save NAME     # eval/results/NAME.json
    python -m rag.eval_tables --long          # long-document set: 3 big table files in data_long/
Uses about 2 Gemini calls per question (3 with --compare).
"""

import argparse
import json
import re
import time
from pathlib import Path

from rag.eval_answers import is_refusal
from rag.evaluation import load_eval_documents

TABLE_QUESTIONS = "eval/table_questions.json"
LONG_TABLE_QUESTIONS = "eval/long_questions/tables.json"   # long-document set (2026-12-20)


def grade(item, answer):
    """True if the answer is right: all must_contain words present, or a refusal when expected."""
    if item.get("not_found"):
        return is_refusal(answer)
    text = answer.lower().replace(",", "")          # "1,071" -> "1071"
    # Whole words only: "5" must not match inside "2045", "Io" not inside "Probe-10" ...
    # A key with a decimal point also matches more digits: "326.8" is in "326.843"
    # (the answer gives the full SQL value; the key is rounded). "5" stays strict.
    more = lambda w: r"\d*" if re.fullmatch(r"\d+\.\d+", w) else ""
    found = lambda w: re.search(rf"(?<![\w.]){re.escape(w.lower().replace(',', ''))}{more(w)}(?![\w])", text)
    # Long set: "703.9|704" = either version is right (a model may round)
    return not is_refusal(answer) and all(any(found(alt) for alt in w.split("|")) for w in item["must_contain"])


def with_retry(fn, *args):
    """Free tier: wait and retry twice on a busy or rate-limited model.
    Returns fn's result, or the error text if every try failed."""
    for attempt in range(3):
        try:
            return fn(*args)
        except Exception as e:
            if attempt == 2:
                return f"ERROR {type(e).__name__}: {str(e)[:100]}"
            time.sleep(15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true", help="also run the normal search pipeline")
    parser.add_argument("--routed", action="store_true", help="Phase 5.2: let the router choose, as the app does")
    parser.add_argument("--long", action="store_true",
                        help="the long-document set: eval/long_questions/tables.json on the files in data_long/")
    parser.add_argument("--ids", nargs="+", help="only these questions (a follow-up brings its first question)")
    parser.add_argument("--save", help="save to eval/results/NAME.json")
    args = parser.parse_args()
    if args.long and (args.compare or args.routed):
        parser.error("--long works with text-to-SQL only (no --compare / --routed)")

    from rag.table_qa import TableDB, ask_tables
    if args.long:
        items = json.loads(Path(LONG_TABLE_QUESTIONS).read_text(encoding="utf-8"))["questions"]
        db = TableDB(data_folder="data_long", only={item["file"] for item in items})
        print(f"{len(db)} tables: {', '.join(db.sources)}\n")
    else:
        items = json.loads(Path(TABLE_QUESTIONS).read_text(encoding="utf-8"))
        db = TableDB("data", only=load_eval_documents())          # only the evaluation's fixed files
    if args.ids:
        wanted = set(args.ids) | {item["follows"] for item in items if item["id"] in args.ids and item.get("follows")}
        items = [item for item in items if item["id"] in wanted]
    answers = {}      # id -> (question, answer), for follow-ups in the long set
    if args.compare or args.routed:
        from rag.evaluation import load_eval_store
        from rag.pipeline import answer_question, ask
        store = load_eval_store()

    rows = []
    for item in items:
        if args.routed:
            reply = with_retry(answer_question, store, db, item["question"])
            reply = reply if isinstance(reply, str) else (reply[0], reply[1], f"[{reply[2]}] {reply[3]}")
        else:
            question = item["question"]
            if item.get("follows"):
                # As the app does (Phase 6.2): rewrite "And in 2026?" into a full
                # question, using the turn it follows. One more Gemini call.
                from rag.memory import Conversation, condense
                conversation = Conversation()
                conversation.add(*answers[item["follows"]])
                question = with_retry(condense, conversation, question)
            reply = with_retry(ask_tables, db, question)
        answer, results, sql = (reply, [], "") if isinstance(reply, str) else reply
        answers[item["id"]] = (item["question"], answer)
        row = {"id": item["id"], "question": item["question"], "needs": item["needs"],
               "sql": sql, "answer": answer, "correct": grade(item, answer)}
        if item.get("follows"):
            row["asked_as"] = question
        if args.compare:
            reply = with_retry(ask, store, item["question"])
            rag_answer = reply if isinstance(reply, str) else reply[0]
            row.update(search_answer=rag_answer, search_correct=grade(item, rag_answer))
        rows.append(row)
        marks = ("OK " if row["correct"] else "BAD") + (
            ("  search " + ("OK " if row["search_correct"] else "BAD")) if args.compare else "")
        print(f"{item['id']} {marks}  {item['question']}\n     SQL: {sql or '(none)'}\n     AI:  {answer[:150]}")
        if args.compare:
            print(f"     search: {row['search_answer'][:150]}")

    total = len(rows)
    summary = {"table_qa_correct": sum(r["correct"] for r in rows), "questions": total}
    print(f"\nText-to-SQL: {summary['table_qa_correct']}/{total} correct")
    if args.compare:
        summary["search_correct"] = sum(r["search_correct"] for r in rows)
        print(f"Search pipeline: {summary['search_correct']}/{total} correct")
    if args.save:
        path = Path("eval/results") / f"{args.save}.json"
        path.write_text(json.dumps({"summary": summary, "questions": rows}, indent=2, ensure_ascii=False),
                        encoding="utf-8")
        print(f"Saved to {path}")


if __name__ == "__main__":
    main()
