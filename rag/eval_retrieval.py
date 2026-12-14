"""
PHASE 1.2: SCORING RETRIEVAL
============================

Goal: run every question in the answer key through retrieval (Step 4) and
check whether the RIGHT chunks came back. No LLM is involved, so this is
fast, free and gives the same result every run.

    question  --search()-->  top k sources, best first
                                 |
                                 v  compare with the answer key's `sources`
                             hit?  rank?  recall?

The three numbers per question:

    hit      did retrieval find what the `match` rule asks for?
               any -> at least one expected source is in the top k
               all -> every expected source is in the top k
    rank     position of the FIRST expected source (1 = top), None if missing
    recall   share of expected sources that were found (1 of 2 -> 0.5)

Averaged over questions they become:

    hit rate   share of questions that were a hit            ("did we find it?")
    MRR        mean reciprocal rank: average of 1/rank       ("how high up?")
               rank 1 -> 1.0, rank 2 -> 0.5, rank 3 -> 0.33, missing -> 0
    recall     average recall                                ("how much of it?")

Out-of-scope questions (match "none") have nothing to find, so they are left
out of these averages. For them we report whether retrieval returned NOTHING
above min_score (a "clean rejection"). Usually it won't: some chunk is always
a bit similar, which is why the LLM must still say "not found" (Phase 1.3).

Run it:   python -m rag.eval_retrieval
          python -m rag.eval_retrieval --save baseline   (also writes eval/results/baseline.json)
"""

import argparse
import json
from pathlib import Path

from rag import query_rewriter
from rag.evaluation import DEFAULT_EVAL_FILE, load_eval_set, load_eval_store, validate_eval_set
from rag.pipeline import MIN_SCORE, TOP_K
from rag.retriever import format_source, list_files, resolve_files, search

RESULTS_FOLDER = "eval/results"


def retrieved_sources(store, question, k=TOP_K, min_score=MIN_SCORE, files=None):
    """
    Search, and return the sources best-first plus the top score.
        ["planets.csv, row 4", "planets.csv, row 5", ...], 0.71
    If two chunks come from the same source (e.g. two chunks of one text file)
    the source is kept once, at its best rank.
    """
    results = search(store, question, k=k, min_score=min_score, sources=files)
    sources = []
    for r in results:
        name = format_source(r.metadata)
        if name not in sources:
            sources.append(name)
    top_score = results[0].score if results else None
    return sources, top_score


def score_question(item, sources):
    """
    Compare what retrieval returned with what the answer key expects.

    item     one question from the answer key
    sources  retrieved sources, best first

    Returns a dict like:
        {"hit": True, "rank": 2, "reciprocal_rank": 0.5, "recall": 1.0}
    """
    expected = item["sources"]

    if item["match"] == "none":
        # Nothing to find. "Correct" = retrieval returned nothing at all.
        return {"hit": None, "rank": None, "reciprocal_rank": None, "recall": None,
                "clean_rejection": len(sources) == 0}

    # Positions (1-based) of every expected source that was retrieved.
    found_ranks = [sources.index(s) + 1 for s in expected if s in sources]
    rank = min(found_ranks) if found_ranks else None

    if item["match"] == "all":
        hit = len(found_ranks) == len(expected)
    else:  # "any"
        hit = len(found_ranks) > 0

    return {
        "hit": hit,
        "rank": rank,
        "reciprocal_rank": 1 / rank if rank else 0.0,
        "recall": len(found_ranks) / len(expected),
    }


def expected_files(item, files):
    """
    Phase 4.5: the stored sources of the files a question's answer is in,
    e.g. "space_report.pdf, section Exoplanets, page 1" -> ["data\\space_report.pdf"].
    None for out-of-scope questions (nothing to filter on).
    """
    names = {s.split(",")[0] for s in item["sources"]}
    return resolve_files(files, sorted(names))[0] if names else None


def evaluate_retrieval(store, eval_set, k=TOP_K, min_score=MIN_SCORE, filter_expected=False):
    """
    Run every question through retrieval and score it. One dict per question.
    filter_expected (Phase 4.5): search each question ONLY in the files its
    answer is in, as a user would with "/only space_report.pdf".
    """
    files = list_files(store) if filter_expected else None
    rows = []
    for item in eval_set:
        only = expected_files(item, files) if filter_expected else None
        sources, top_score = retrieved_sources(store, item["question"], k, min_score, only)
        rows.append({
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "expected": item["sources"],
            "retrieved": sources,
            "top_score": top_score,
            **score_question(item, sources),
        })
    return rows


def summarize(rows):
    """
    Average the per-question scores, overall and per category.
    Returns {"overall": {...}, "by_category": {"fact": {...}, ...}}.
    """
    def average(group):
        scored = [r for r in group if r["hit"] is not None]        # skip out_of_scope
        rejections = [r for r in group if r["hit"] is None]
        summary = {"questions": len(group), "scored": len(scored)}
        if scored:
            summary["hit_rate"] = sum(r["hit"] for r in scored) / len(scored)
            summary["mrr"] = sum(r["reciprocal_rank"] for r in scored) / len(scored)
            summary["recall"] = sum(r["recall"] for r in scored) / len(scored)
        if rejections:
            summary["clean_rejections"] = sum(r["clean_rejection"] for r in rejections)
        return summary

    categories = sorted({r["category"] for r in rows})
    return {
        "overall": average(rows),
        "by_category": {c: average([r for r in rows if r["category"] == c]) for c in categories},
    }


def print_report(rows, summary, k, min_score):
    print(f"Retrieval evaluation: {len(rows)} questions, k={k}, min_score={min_score}\n")

    print(f"{'id':<4} {'category':<13} {'hit':<5} {'rank':<5} {'top':<5} retrieved (best first)")
    for r in rows:
        if r["hit"] is None:
            hit = "ok" if r["clean_rejection"] else "-"
        else:
            hit = "yes" if r["hit"] else "NO"
        rank = str(r["rank"]) if r["rank"] else "-"
        top = f"{r['top_score']:.2f}" if r["top_score"] is not None else "-"
        print(f"{r['id']:<4} {r['category']:<13} {hit:<5} {rank:<5} {top:<5} {', '.join(r['retrieved']) or '(nothing)'}")

    # n = questions that count towards the scores (out_of_scope ones are reported separately)
    print(f"\n{'category':<13} {'n':>3} {'hit rate':>9} {'MRR':>6} {'recall':>7}")
    groups = list(summary["by_category"].items()) + [("OVERALL", summary["overall"])]
    for name, s in groups:
        if "hit_rate" in s:
            print(f"{name:<13} {s['scored']:>3} {s['hit_rate']:>9.0%} {s['mrr']:>6.2f} {s['recall']:>7.0%}")
        else:
            print(f"{name:<13} {'-':>3}   clean rejections: {s['clean_rejections']}/{s['questions']}")

    misses = [r for r in rows if r["hit"] is False]
    if misses:
        print("\nMisses (expected source not in the top k):")
        for r in misses:
            print(f"  {r['id']} \"{r['question']}\"")
            print(f"      expected  {', '.join(r['expected'])}")
            print(f"      got       {', '.join(r['retrieved']) or '(nothing)'}")


def save_report(name, rows, summary, k, min_score):
    path = Path(RESULTS_FOLDER) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {"settings": {"k": k, "min_score": min_score, "eval_file": DEFAULT_EVAL_FILE},
              "summary": summary, "questions": rows}
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score retrieval against the answer key.")
    parser.add_argument("--k", type=int, default=TOP_K, help=f"chunks to retrieve (default {TOP_K})")
    parser.add_argument("--min-score", type=float, default=MIN_SCORE, help=f"default {MIN_SCORE}")
    parser.add_argument("--save", metavar="NAME", help=f"also save results to {RESULTS_FOLDER}/NAME.json")
    parser.add_argument("--filter-expected", action="store_true",
                        help="Phase 4.5: search each question only in the files its answer is in")
    args = parser.parse_args()

    store = load_eval_store()   # fixed documents only (eval/documents.txt)
    eval_set = load_eval_set()

    problems = validate_eval_set(eval_set, store)
    if problems:
        print("The answer key has problems; fix them first (python -m rag.evaluation):")
        for p in problems:
            print("  -", p)
        raise SystemExit(1)

    rows = evaluate_retrieval(store, eval_set, k=args.k, min_score=args.min_score,
                              filter_expected=args.filter_expected)
    summary = summarize(rows)
    print_report(rows, summary, args.k, args.min_score)
    if query_rewriter.failures:
        # Phase 4.4: a failed rewrite silently falls back to the question alone,
        # so this run doesn't measure rewriting fully. Rewrites are cached: run again.
        print(f"\nWARNING: query rewriting failed for {query_rewriter.failures} question(s); "
              "run again (successful rewrites are cached).")

    # How the overall hit rate changes with k: is the answer just below the cut-off?
    print("\nHit rate / MRR at different k:")
    for k in range(1, 6):
        s = summarize(evaluate_retrieval(store, eval_set, k=k, min_score=args.min_score,
                                         filter_expected=args.filter_expected))["overall"]
        print(f"  k={k}  hit rate {s['hit_rate']:.0%}  MRR {s['mrr']:.2f}")

    if args.save:
        print(f"\nSaved to {save_report(args.save, rows, summary, args.k, args.min_score)}")
