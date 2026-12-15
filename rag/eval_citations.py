"""
PHASE 6.1: EVALUATE CITATIONS
=============================

The app now lists only the sources the answer cites. Is that list right?
For every question of eval/sample_questions.json (search path, one Gemini
call each), compare the cited sources with the answer key:

  shown before   sources listed before Phase 6.1 (all retrieved, usually 4)
  shown now      sources listed now (only the cited ones)
  cited correct  the answer cites at least one source from the answer key
  dropped        an answer-key source was retrieved but NOT cited (the
                 user no longer sees it in the list)
  extra          cited sources that are not in the answer key. Not always
                 wrong: the key lists the main source only (a lower bound)
  invalid        citations with no source, e.g. [7] of 4
  no citations   answers (not refusals) that cite nothing

    python -m rag.eval_citations
    python -m rag.eval_citations --save NAME     # eval/results/NAME.json
"""

import argparse
import json
from pathlib import Path

from rag.eval_answers import is_refusal
from rag.eval_tables import with_retry
from rag.evaluation import load_eval_set, load_eval_store
from rag.generator import split_citations
from rag.pipeline import ask
from rag.retriever import format_source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", help="save to eval/results/NAME.json")
    args = parser.parse_args()

    store = load_eval_store()
    rows = []
    for item in load_eval_set():
        reply = with_retry(ask, store, item["question"])
        if isinstance(reply, str):                      # Gemini failed 3 times
            print(f"{item['id']} ERROR {reply}")
            continue
        answer, results = reply
        refused = is_refusal(answer)
        cited, not_cited, invalid = split_citations(answer, results)
        cited_sources = [format_source(r.metadata) for _, r in cited]
        retrieved = [format_source(r.metadata) for r in results]
        expected = item["sources"]
        row = {"id": item["id"], "question": item["question"], "answer": answer,
               "refused": refused, "retrieved": retrieved, "cited": cited_sources,
               "invalid": invalid, "shown_before": len(results),
               "shown_now": len(results) if refused or not cited else len(cited)}
        if expected and not refused:
            row["cited_correct"] = any(s in expected for s in cited_sources)
            row["dropped"] = [s for s in expected if s in retrieved and s not in cited_sources]
            row["extra"] = [s for s in cited_sources if s not in expected]
        rows.append(row)
        flag = "" if row.get("cited_correct", True) else "  <- WRONG CITATION"
        print(f"{item['id']} shown {row['shown_before']} -> {row['shown_now']}  cited {cited_sources}"
              f"{'  invalid ' + str(invalid) if invalid else ''}{flag}")

    answered = [r for r in rows if "cited_correct" in r]
    summary = {
        "questions": len(rows),
        "avg_shown_before": round(sum(r["shown_before"] for r in rows) / len(rows), 2),
        "avg_shown_now": round(sum(r["shown_now"] for r in rows) / len(rows), 2),
        "answered_with_key": len(answered),
        "cited_correct": sum(r["cited_correct"] for r in answered),
        "answers_with_dropped_key_source": sum(bool(r["dropped"]) for r in answered),
        "answers_with_extra_citations": sum(bool(r["extra"]) for r in answered),
        "invalid_citations": sum(len(r["invalid"]) for r in rows),
        "answers_without_citations": sum(not r["refused"] and not r["cited"] for r in rows),
    }
    print(f"\nSources shown per answer: {summary['avg_shown_before']} before -> {summary['avg_shown_now']} now")
    print(f"Answers citing a correct source: {summary['cited_correct']}/{summary['answered_with_key']}")
    print(f"Answers that dropped an answer-key source: {summary['answers_with_dropped_key_source']}; "
          f"with extra citations: {summary['answers_with_extra_citations']}; "
          f"invalid citations: {summary['invalid_citations']}; "
          f"answers without citations: {summary['answers_without_citations']}")
    if args.save:
        path = Path("eval/results") / f"{args.save}.json"
        path.write_text(json.dumps({"summary": summary, "questions": rows}, indent=2, ensure_ascii=False),
                        encoding="utf-8")
        print(f"Saved to {path}")


if __name__ == "__main__":
    main()
