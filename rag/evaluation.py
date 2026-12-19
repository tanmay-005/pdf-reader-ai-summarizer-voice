"""
PHASE 1.1: THE EVALUATION SET
=============================

Goal: a fixed list of test questions where we already KNOW the right answer
and which document it comes from. It's our "answer key".

    eval/sample_questions.json
        question  ->  what we ask the pipeline
        answer    ->  the correct answer (used in Phase 1.3 to grade the LLM)
        sources   ->  which chunk(s) hold the answer (used in Phase 1.2 to
                      grade retrieval)

Why: until now we judged changes by eye ("that answer looks right"). With an
answer key we can run ALL questions after every change and get a score, so we
KNOW whether a change helped or hurt.

This file only loads and checks the answer key. Phase 1.2 adds retrieval
scores, Phase 1.3 adds answer scores.

Each question has a `category`, so scores can be split by question type
(a change might help "paraphrase" questions but hurt "structured" ones):

    fact          answer is stated directly in the text file
    structured    answer is one CSV row / JSON record
    paraphrase    question uses different words from the document
    comparison    needs comparing values across rows ("the most", "closest")
    multi_source  needs several chunks together
    out_of_scope  answer is NOT in the documents; correct reply is "not found"
    exact_id      question names an exact ID or code ("Probe-33", "MAG-3490") (Phase 4.2)
    messy         typos, abbreviations, vague wording ("wy is venus so hott", "jwst launch date") (Phase 4.4b)

`match` says what counts as finding the right sources:
    any   at least one of `sources` must be retrieved
    all   every one of `sources` must be retrieved
    none  nothing relevant exists (out_of_scope questions)
"""

import json
from collections import Counter
from pathlib import Path

from rag.retriever import format_source
from rag.vector_store import sync_index

CATEGORIES = {"fact", "structured", "paraphrase", "comparison", "multi_source", "out_of_scope", "exact_id", "messy",
              "form"}   # form: eval/form_questions.json ("in simple language", "in 3 bullets" ...)
MATCH_RULES = {"any", "all", "none"}
REQUIRED_FIELDS = ("id", "category", "question", "answer", "sources", "match")

DEFAULT_EVAL_FILE = "eval/sample_questions.json"

# The evaluation's FIXED documents and its own index. If the evaluation used
# everything in data/, every file you add would change the scores (Phase 4.1a:
# a new file repeating facts dropped the hit rate 95% -> 92%, which looked like
# a regression but wasn't). A test must always run on the same inputs.
EVAL_DOCUMENTS_FILE = "eval/documents.txt"
EVAL_DB_FOLDER = "vector_db/eval"


def load_eval_documents(path=EVAL_DOCUMENTS_FILE):
    """The file names listed in eval/documents.txt (blank lines and # comments skipped)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}


def load_eval_store(data_folder="data", backend=None, verbose=True):
    """
    The index the evaluation runs on: ONLY the files in eval/documents.txt,
    kept in vector_db/eval/<backend>/ (separate from the app's index, and
    synced incrementally like it). Stops with a clear message if one of the
    documents is missing, because then the scores would mean nothing.
    """
    documents = load_eval_documents()
    found = {Path(p).name for p in Path(data_folder).rglob("*") if p.is_file()}
    missing = sorted(documents - found)
    if missing:
        raise SystemExit(f"Evaluation documents missing from {data_folder}/: {', '.join(missing)}\n"
                         f"Restore them (git checkout {data_folder}) or re-run scripts/make_sample_docs.py.")
    store, report = sync_index(data_folder, EVAL_DB_FOLDER, backend=backend, only=documents)
    if verbose and not report.nothing_changed:
        print(f"[evaluation index] {report}")
    return store


def load_eval_set(path=DEFAULT_EVAL_FILE):
    """Read the answer key: a list of dicts, one per test question."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_eval_set(eval_set, store):
    """
    Check the answer key itself is correct BEFORE trusting any score it gives.
    Returns a list of problems (empty list = all good).

    The most important check: every source named in the answer key must
    actually exist in the index. A typo like "planets.csv, row 6" would make
    a question impossible to pass, and the score would blame the pipeline
    for a mistake in the test.
    """
    problems = []
    known_sources = {format_source(m) for m in store.all_metadata()}  # e.g. "planets.csv, row 4"
    seen_ids = set()

    for item in eval_set:
        qid = item.get("id", "<missing id>")

        missing = [f for f in REQUIRED_FIELDS if f not in item]
        if missing:
            problems.append(f"{qid}: missing fields {missing}")
            continue

        if qid in seen_ids:
            problems.append(f"{qid}: duplicate id")
        seen_ids.add(qid)

        if item["category"] not in CATEGORIES:
            problems.append(f"{qid}: unknown category '{item['category']}'")
        if item["match"] not in MATCH_RULES:
            problems.append(f"{qid}: unknown match rule '{item['match']}'")

        # out_of_scope questions must have no sources and no answer;
        # every other question must have both.
        if item["match"] == "none":
            if item["sources"] or item["answer"] is not None:
                problems.append(f"{qid}: match 'none' must have no sources and answer null")
        else:
            if not item["sources"]:
                problems.append(f"{qid}: needs at least one source")
            if not item["answer"]:
                problems.append(f"{qid}: needs an expected answer")

        for source in item["sources"]:
            if source not in known_sources:
                problems.append(f"{qid}: source '{source}' is not in the index")

    return problems


if __name__ == "__main__":
    # Try it:  python -m rag.evaluation
    store = load_eval_store()
    eval_set = load_eval_set()

    print(f"Loaded {len(eval_set)} test questions from {DEFAULT_EVAL_FILE}")
    print(f"Evaluated on {len(load_eval_documents())} fixed documents from {EVAL_DOCUMENTS_FILE}\n")

    print("Questions per category:")
    for category, count in sorted(Counter(q["category"] for q in eval_set).items()):
        print(f"  {category:<13} {count}")

    print("\nSources the index knows about (what 'sources' may contain):")
    for source in sorted({format_source(m) for m in store.all_metadata()}):
        print(f"  {source}")

    problems = validate_eval_set(eval_set, store)
    print()
    if problems:
        print(f"{len(problems)} problem(s) found:")
        for p in problems:
            print("  -", p)
    else:
        print("Answer key is valid: every question is well-formed and every source exists.")
