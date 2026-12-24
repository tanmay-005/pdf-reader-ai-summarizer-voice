"""
LONG-DOCUMENT TEST, PART 1: RETRIEVAL
=====================================

Goal: measure how well search finds the right chunk in LONG documents
(10-130 pages, 2-3 per format). The questions are in eval/long_questions/
(one file per format, written 2026-12-20). The 16 documents are in data_long/
(not in git; get them with scripts/get_long_docs.py).

No LLM is used here, so this part is free and gives the same result every run.

How a question is scored (same rule as Phase 3.3):

    question --search()--> top 4 chunks, best first
    hit   = one of the 4 chunks contains the question's evidence phrase
            (or one of its "also" phrases: the same fact in another place)
    rank  = position of the first such chunk (1 = top)

    two_sections questions have evidence_all: TWO facts from two places.
    They are a hit only if BOTH phrases are in the top 4.

Two search modes, because the app has both:

    file  the user picked the document (search only that file)
    all   the user asks the whole library of 16 documents

Left out of the hit rate:
    summary       route "document": the whole document goes to the LLM, no search
    out_of_scope  nothing to find; we report how often search returns NOTHING
    follow_up     the app first rewrites "And of the Node sailcraft?" into a full
                  question with the LLM (Phase 6.2). Here we search with the
                  short question as it is, so the number shows what that
                  rewriting has to fix. Reported on its own line.

Results are split by format, by question type and by POSITION in the document
(start / middle / end): the main question for long documents is whether facts
near the end are found as well as facts near the start.

Run it:   python -m rag.eval_long
          python -m rag.eval_long --save long_baseline   (writes eval/results/long_baseline.json)
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from rag.pipeline import MIN_SCORE, TOP_K
from rag.retriever import files_named_in, list_files, resolve_files, search
from rag.vector_store import sync_index

DATA_FOLDER = "data_long"
DB_FOLDER = "vector_db/long"            # its own index; vector_db/ is git-ignored
QUESTION_FOLDER = Path("eval/long_questions")
TEXT_FORMATS = ["pdf", "scanned_pdf", "docx", "pptx", "html", "txt"]   # tables.json goes to SQL
SCORED_TYPES = {"fact", "number", "paraphrase", "trap", "two_sections"}
RESULTS_FOLDER = Path("eval/results")


def normal(text):
    """Lower case, single spaces, no hyphens: some evidence phrases were copied
    with a line-end split ("config-uration"), and the loader now repairs those."""
    return " ".join(text.lower().replace("-", "").split())


def phrase_groups(q):
    """
    The phrases that must ALL be found, each as a list of accepted versions.
        evidence + also   -> [[evidence, also1, also2]]   (any one of them)
        evidence_all      -> [[phrase1], [phrase2]]       (both of them)
    """
    if q.get("evidence_all"):
        return [[normal(p)] for p in q["evidence_all"]]
    if q.get("evidence"):
        return [[normal(p) for p in [q["evidence"], *q.get("also", [])]]]
    return []


def score(results, groups):
    """Rank (1-based) at which the LAST needed group was found, or None if one is missing."""
    texts = [normal(r.text) for r in results]
    ranks = []
    for group in groups:
        rank = next((n for n, t in enumerate(texts, start=1) if any(p in t for p in group)), None)
        if rank is None:
            return None
        ranks.append(rank)
    return max(ranks)


def load_questions():
    questions = []
    for fmt in TEXT_FORMATS:
        data = json.loads((QUESTION_FOLDER / f"{fmt}.json").read_text(encoding="utf-8"))
        for q in data["questions"]:
            questions.append({**q, "format": fmt})
    return questions


def run(store, questions, mode):
    files = list_files(store)
    rows = []
    for q in questions:
        if q["type"] == "summary":
            continue
        sources = None
        if mode == "file":
            sources, unknown = resolve_files(files, [q["file"]])
            if unknown:
                raise SystemExit(f"{q['file']} is not in the index: is it in {DATA_FOLDER}/?")
        results = search(store, q["question"], k=TOP_K, min_score=MIN_SCORE, sources=sources)
        row = {"id": q["id"], "format": q["format"], "type": q["type"], "position": q["position"],
               "file": q["file"], "results": len(results)}
        if q["type"] != "out_of_scope":
            row["rank"] = score(results, phrase_groups(q))
            # where the wrong answers came from (other files, in "all" mode)
            row["top_sources"] = [Path(r.metadata["source"]).name for r in results]
        rows.append(row)
    return rows


def history_before(store, before, sources):
    """A conversation with one turn: the question `before`, its answer key, and
    the source that a right answer cites (the chunk with the evidence)."""
    from rag.memory import Conversation
    found = search(store, before["question"], k=TOP_K, min_score=MIN_SCORE, sources=sources)
    cited = (score(found, phrase_groups(before)) or 1) if found else 0
    history = Conversation()
    history.add(before["question"], before["answer"] + (f" [{cited}]" if cited else ""), found)
    return history


def run_follow_ups(store, questions):
    """
    The 26 follow-ups as the app does them: rewrite with the turn before (1
    Gemini call each), then search.
    """
    from rag import memory
    files, by_id, rows = list_files(store), {q["id"]: q for q in questions}, []
    for q in questions:
        if q["type"] != "follow_up":
            continue
        sources, _ = resolve_files(files, [q["file"]])
        history = history_before(store, by_id[q["follows"]], sources)
        for wait in (20, 60, None):
            question = memory.condense(history, q["question"])
            if not memory.last_failed():
                break
            if wait is None:
                raise SystemExit("The question could not be rewritten (Gemini limit?). Nothing was saved.")
            time.sleep(wait)
        row = {"id": q["id"], "question": q["question"], "asked_as": question}
        for mode, only in (("file", sources), ("all", files_named_in(question, files) or None)):
            row[mode] = score(search(store, question, k=TOP_K, min_score=MIN_SCORE, sources=only), phrase_groups(q))
        rows.append(row)
        print(f"  {q['id']}  file {row['file'] or '-'}  all {row['all'] or '-'}  {q['question']}  ->  {question}", flush=True)
    print(f"follow-ups after the rewrite: {len(rows)}   found: file {sum(bool(r['file']) for r in rows)}, "
          f"all files {sum(bool(r['all']) for r in rows)}")
    return rows


def summarise(rows):
    def rate(group):
        return {"n": len(group),
                "hit": round(sum(r["rank"] is not None for r in group) / len(group), 3),
                "mrr": round(sum(1 / r["rank"] for r in group if r["rank"]) / len(group), 3)}

    scored = [r for r in rows if r["type"] in SCORED_TYPES]
    by = lambda key: {k: rate(g) for k, g in sorted(group_by(scored, key).items())}
    oos = [r for r in rows if r["type"] == "out_of_scope"]
    follow = [r for r in rows if r["type"] == "follow_up"]
    return {
        "all": rate(scored),
        "by_format": by("format"),
        "by_type": by("type"),
        "by_position": by("position"),
        "by_file": by("file"),
        "follow_up_as_typed": rate(follow) if follow else None,
        "out_of_scope_clean": f"{sum(r['results'] == 0 for r in oos)}/{len(oos)}",
        "misses": [r["id"] for r in scored if r["rank"] is None],
        "follow_up_misses": [r["id"] for r in follow if r["rank"] is None],
    }


def group_by(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return groups


def show(name, summary):
    a = summary["all"]
    print(f"\n=== mode: {name} ===   {a['n']} questions   hit {a['hit']:.0%}   MRR {a['mrr']:.2f}")
    for title, key in [("format", "by_format"), ("type", "by_type"), ("position", "by_position"), ("file", "by_file")]:
        print(f"  by {title}:")
        for k, v in summary[key].items():
            print(f"    {k:32} {v['n']:3}   hit {v['hit']:6.0%}   MRR {v['mrr']:.2f}")
    f = summary["follow_up_as_typed"]
    print(f"  follow-ups searched as typed: {f['n']}   hit {f['hit']:.0%}   (the app rewrites them first)")
    print(f"  out-of-scope with NO results: {summary['out_of_scope_clean']}")
    print(f"  misses: {' '.join(summary['misses']) or 'none'}")


def main():
    parser = argparse.ArgumentParser(description="Retrieval test on the long-document set.")
    parser.add_argument("--save", help="also write eval/results/<name>.json")
    parser.add_argument("--follow-ups", action="store_true",
                        help="only the follow-up questions, rewritten by Gemini as in the app (26 calls)")
    parser.add_argument("--formats", nargs="+", choices=TEXT_FORMATS, default=TEXT_FORMATS,
                        help="test only these formats (quicker while working on one loader)")
    parser.add_argument("--mode", choices=["file", "all", "both"], default="both")
    args = parser.parse_args()

    start = time.time()
    store, report = sync_index(DATA_FOLDER, DB_FOLDER)
    if not report.nothing_changed:
        print(report)
    print(f"Index: {len(store)} chunks from {len(list_files(store))} files ({time.time() - start:.0f} s)")

    questions = [q for q in load_questions() if q["format"] in args.formats]
    if args.follow_ups:
        rows = run_follow_ups(store, questions)
        if args.save:
            (RESULTS_FOLDER / f"{args.save}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        return
    out = {"top_k": TOP_K, "min_score": MIN_SCORE, "chunks": len(store), "modes": {}}
    for mode in (["file", "all"] if args.mode == "both" else [args.mode]):
        start = time.time()
        rows = run(store, questions, mode)
        summary = summarise(rows)
        show(mode, summary)
        print(f"  ({time.time() - start:.0f} s)")
        out["modes"][mode] = {"summary": summary, "questions": rows}

    if args.save:
        RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
        path = RESULTS_FOLDER / f"{args.save}.json"
        path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
