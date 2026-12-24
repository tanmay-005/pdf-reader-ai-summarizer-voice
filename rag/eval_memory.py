"""
PHASE 6.2: EVALUATE CONVERSATION MEMORY
=======================================

eval/conversations.json holds short conversations. Each follow-up turn has:
  must_contain     words the ANSWER must contain (whole words, as in eval_tables)
  standalone_has   words the rewritten question must contain ("Venus" for "it")
  standalone_lacks words it must NOT contain (a new topic must not drag old ones in)

Every conversation runs twice through the full app path (routing, tables,
search, answer):
  with memory      each turn is condensed with the conversation so far
  without memory   each follow-up is asked alone, as before Phase 6.2
First turns are the same in both runs, so they are asked once.

    python -m rag.eval_memory
    python -m rag.eval_memory --save NAME     # eval/results/NAME.json
About 3 Gemini calls per follow-up with memory, 2 without.
"""

import argparse
import json
import time
from pathlib import Path

from rag import memory
from rag.eval_tables import grade
from rag.evaluation import load_eval_documents, load_eval_store
from rag.memory import Conversation, condense
from rag.pipeline import answer_question
from rag.table_qa import TableDB

CONVERSATIONS = "eval/conversations.json"


def ask_with_retry(store, tables, question):
    for attempt in range(3):
        try:
            return answer_question(store, tables, question)[:2]
        except Exception as e:
            if attempt == 2:
                return f"ERROR {type(e).__name__}: {str(e)[:80]}", []
            time.sleep(15)


def contains(text, words):
    return all(w.lower() in text.lower() for w in words)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", help="save to eval/results/NAME.json")
    args = parser.parse_args()

    store = load_eval_store()
    tables = TableDB("data", only=load_eval_documents())
    conversations = json.loads(Path(CONVERSATIONS).read_text(encoding="utf-8"))
    rows = []
    for conv in conversations:
        history = Conversation()
        print(f"--- {conv['id']}")
        for n, turn in enumerate(conv["turns"]):
            question = turn["question"]
            standalone = condense(history, question)
            answer, results = ask_with_retry(store, tables, standalone)
            history.add(standalone, answer, results)
            row = {"conversation": conv["id"], "turn": n + 1, "question": question,
                   "standalone": standalone, "answer": answer,
                   "correct": bool(grade(turn, answer))}
            if n > 0:   # a follow-up: also check the rewrite, and ask it WITHOUT memory
                row["rewrite_ok"] = (contains(standalone, turn.get("standalone_has", []))
                                     and not any(w.lower() in standalone.lower()
                                                 for w in turn.get("standalone_lacks", [])))
                alone, _ = ask_with_retry(store, tables, question)
                row.update(answer_without_memory=alone, correct_without_memory=bool(grade(turn, alone)))
            rows.append(row)
            print(f"  {question}")
            if n > 0:
                print(f"    understood as: {standalone}   rewrite {'OK' if row['rewrite_ok'] else 'BAD'}")
                print(f"    without memory: {'OK ' if row['correct_without_memory'] else 'BAD'} "
                      f"{row['answer_without_memory'][:90]!r}")
            print(f"    with memory:    {'OK ' if row['correct'] else 'BAD'} {answer[:90]!r}")

    follow_ups = [r for r in rows if r["turn"] > 1]
    first = [r for r in rows if r["turn"] == 1]
    summary = {
        "conversations": len(conversations),
        "first_turns_correct": f"{sum(r['correct'] for r in first)}/{len(first)}",
        "follow_ups": len(follow_ups),
        "rewrites_ok": sum(r["rewrite_ok"] for r in follow_ups),
        "follow_ups_correct_with_memory": sum(r["correct"] for r in follow_ups),
        "follow_ups_correct_without_memory": sum(r["correct_without_memory"] for r in follow_ups),
        "condense_failures": memory.failures,
    }
    print(f"\nFollow-up answers: {summary['follow_ups_correct_without_memory']}/{len(follow_ups)} without memory "
          f"-> {summary['follow_ups_correct_with_memory']}/{len(follow_ups)} with memory")
    print(f"Rewrites correct: {summary['rewrites_ok']}/{len(follow_ups)}; first turns correct: "
          f"{summary['first_turns_correct']}; condensing failures: {memory.failures}")
    if args.save:
        path = Path("eval/results") / f"{args.save}.json"
        path.write_text(json.dumps({"summary": summary, "turns": rows}, indent=2, ensure_ascii=False),
                        encoding="utf-8")
        print(f"Saved to {path}")


if __name__ == "__main__":
    main()
