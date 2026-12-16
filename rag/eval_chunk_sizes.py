"""
PHASE 3.3: COMPARE CHUNK SIZES
==============================

How big should a chunk be? Two forces pull in opposite directions:

  small chunks   one topic each, so the vector of a chunk is "sharp" and the
                 right chunk ranks high. But a fact can be cut in two, and the
                 4 chunks we give Gemini hold little context.
  big chunks     more context for Gemini, fewer cuts. But one chunk mixes
                 several topics, so its vector is "blurred". And MiniLM reads
                 only the first 254 tokens: in a bigger chunk the end is not in
                 the vector at all (keyword search and the reranker still read it).

The Phase 3.1 test (rag/eval_chunking.py) used dense search + reranking only.
This test uses the REAL search of the app for every setting: a Qdrant index
(hybrid: embeddings + BM25 keywords, DBSF fusion), MIN_SCORE, then the
reranker keeps the best 4 (retriever.search). Same documents and 70 questions
(eval/chunking_questions.json + the paper's questions, if the PDF is in data/).
All settings keep the Phase 3.2 structure (Markdown split at headings, heading
path, paragraph breaks). Only the size or the overlap changes.

Measured for each setting:
  chunks        how many chunks the documents became
  over          chunks longer than the model reads (254 tokens)
  split         questions whose evidence sentence is in no single chunk (cut in two)
  hit@4 / MRR   a returned chunk contains the evidence sentence (as in 3.1),
                or another sentence that states the same fact ("also")
  paper         hit@4 / MRR on the 18 questions about the research paper
  context       tokens Gemini reads per question (the 4 chunks together):
                more context costs more and can hide the answer in noise
  index s       seconds to embed and index everything

    python -m rag.eval_chunk_sizes
    python -m rag.eval_chunk_sizes --save NAME     # eval/results/NAME.json
No Gemini calls (retrieval only), so it is free and repeatable.

ANSWERS (optional, uses Gemini): a hit only says that the evidence is in the
4 chunks. Smaller chunks give Gemini less text, so the answer can still be
worse. --answers runs the full question -> search -> Gemini answer for some
settings, and the Phase 1.3 judge grades each answer against the expected
answer (correct / partial / incorrect) and the chunks (faithful or not):

    python -m rag.eval_chunk_sizes --answers "100/20,230/46 (now)" --model gemini-3.1-flash-lite
About 4 Gemini calls per question and setting (82 questions x 2 = about 330).
"""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import os

from rag.chunking import chunk_documents, count_tokens
from rag.embeddings import max_tokens
from rag.eval_chunking import PAPER_QUESTIONS, QUESTIONS, evidence_phrases, load_documents, normal, paper_file
from rag.pipeline import MIN_SCORE, TOP_K
from rag.qdrant_store import QdrantStore
from rag.retriever import search

STRUCTURE = dict(unit="tokens", headings=True, paragraphs=True)   # Phase 3.2, kept for all


def size(n, overlap=None):
    """A setting: n tokens, overlap 20% of n unless given (as in 3.1: 230/46)."""
    return dict(STRUCTURE, chunk_size=n, overlap=round(n * 0.2) if overlap is None else overlap)


SETTINGS = [
    # 1. The size (overlap 20% each)
    ("64/13", size(64)),
    ("100/20", size(100)),
    ("150/30", size(150)),
    ("200/40", size(200)),
    ("230/46 (now)", size(230)),
    ("254/51 (model max)", size(254)),
    ("300/60 (over max)", size(300)),     # the vector sees only the first 254 tokens
    ("400/80 (over max)", size(400)),
    # 2. The overlap, at the current size
    ("230/0", size(230, 0)),
    ("230/23 (10%)", size(230, 23)),
    ("230/69 (30%)", size(230, 69)),
]


def evaluate(store, documents, questions, options):
    store.clear()
    start = time.time()
    chunks = chunk_documents(documents, **options)
    store.add_documents(chunks)
    seconds = time.time() - start
    texts = [normal(c.text) for c in chunks]
    sizes = [count_tokens(c.text) for c in chunks]
    limit = max_tokens() - 2

    rows = []
    for q in questions:
        phrases = evidence_phrases(q)
        results = search(store, q["question"], k=TOP_K, min_score=MIN_SCORE)
        rank = next((n for n, r in enumerate(results, start=1)
                     if any(e in normal(r.text) for e in phrases)), None)
        rows.append({"id": q["id"], "rank": rank,
                     "split": not any(e in t for t in texts for e in phrases),
                     "context_tokens": sum(count_tokens(r.text) for r in results)})
    n = len(rows)
    paper = [r for r in rows if r["id"].startswith("pa")]
    return {
        "chunks": len(chunks), "max_tokens": max(sizes), "over_limit": sum(s > limit for s in sizes),
        "split": sum(r["split"] for r in rows),
        "hit": sum(r["rank"] is not None for r in rows) / n,
        "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
        "paper_hit": sum(r["rank"] is not None for r in paper) / len(paper) if paper else None,
        "paper_mrr": sum(1 / r["rank"] for r in paper if r["rank"]) / len(paper) if paper else None,
        "context_tokens": round(sum(r["context_tokens"] for r in rows) / n),
        "index_seconds": round(seconds, 1),
        "misses": [r["id"] for r in rows if r["rank"] is None],
        "questions": rows,
    }


def grade_answers(store, documents, questions, options):
    """Phase 3.3: the full pipeline (search -> Gemini answer), graded by the judge."""
    from rag.eval_answers import POINTS, is_refusal, judge
    from rag.eval_documents import retry
    from rag.generator import generate_answer
    store.clear()
    store.add_documents(chunk_documents(documents, **options))
    rows = []
    for q in questions:
        results = search(store, q["question"], k=TOP_K, min_score=MIN_SCORE)
        answer = retry(generate_answer, q["question"], results) if results else "not found"
        verdict = retry(judge, q["question"], q["answer"], results, answer)
        rows.append({"id": q["id"], "answer": answer, "correctness": verdict.correctness,
                     "faithfulness": verdict.faithfulness, "refused": is_refusal(answer) or not results,
                     "unsupported": verdict.unsupported_claims})
        mark = {"correct": "OK ", "partial": "1/2", "incorrect": "BAD"}[verdict.correctness]
        print(f"    {mark} {q['id']:5} {' '.join(answer.split())[:90]}")
    n = len(rows)
    return {
        "score": sum(POINTS[r["correctness"]] for r in rows) / n,
        "correct": sum(r["correctness"] == "correct" for r in rows),
        "partial": sum(r["correctness"] == "partial" for r in rows),
        "incorrect": sum(r["correctness"] == "incorrect" for r in rows),
        "faithful": sum(r["faithfulness"] == "faithful" for r in rows),
        "refused": sum(r["refused"] for r in rows),
        "questions": n, "rows": rows,
    }


def run_answers(names, questions, documents, save):
    from rag.eval_documents import QuotaUsedUp, check_quota
    from rag.generator import DEFAULT_MODEL
    model = os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
    try:
        check_quota(model)
    except QuotaUsedUp as e:
        raise SystemExit(str(e))
    chosen = [(n, o) for n, o in SETTINGS if n in names]
    print(f"ANSWERS with {model}: {len(questions)} questions x {len(chosen)} settings\n")
    folder = Path(tempfile.mkdtemp(prefix="rag_sizes_"))
    results = {"model": model}
    try:
        store = QdrantStore(folder)
        for name, options in chosen:
            print(f"  {name}")
            results[name] = r = grade_answers(store, documents, questions, options)
            print(f"  {name}: score {r['score']:.0%}  correct {r['correct']}  partial {r['partial']}  "
                  f"incorrect {r['incorrect']}  faithful {r['faithful']}/{r['questions']}  "
                  f"refused {r['refused']}\n")
        store.client.close()
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if save:
        path = Path("eval/results") / f"{save}.json"
        path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved to {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", help="save to eval/results/NAME.json")
    parser.add_argument("--answers", help="comma-separated setting names: grade Gemini's answers (uses Gemini)")
    parser.add_argument("--model", help="Gemini model for --answers (default: GEMINI_MODEL in .env)")
    args = parser.parse_args()
    if args.model:
        os.environ["GEMINI_MODEL"] = args.model   # generate_answer() and judge() both read this

    questions = json.loads(Path(QUESTIONS).read_text(encoding="utf-8"))["questions"]
    if paper_file():
        questions += json.loads(Path(PAPER_QUESTIONS).read_text(encoding="utf-8"))["questions"]
    else:
        print(f"(the research paper is not in data/, so its questions are skipped; see {PAPER_QUESTIONS})")
    documents = load_documents(split_md=True)
    if args.answers:
        names = [n.strip() for n in args.answers.split(",")]
        unknown = [n for n in names if n not in dict(SETTINGS)]
        if unknown:
            raise SystemExit(f"Unknown setting(s): {unknown}. Choose from: {[n for n, _ in SETTINGS]}")
        return run_answers(names, questions, documents, args.save)
    print(f"{len(questions)} questions; real app search (hybrid + MIN_SCORE {MIN_SCORE} + rerank, best {TOP_K})\n")
    print(f"{'setting':20} {'chunks':>6} {'max':>4} {'over':>4} {'split':>5} {'hit@4':>6} {'MRR':>5} "
          f"{'paper':>6} {'p.MRR':>5} {'context':>7} {'index s':>7}  misses")

    folder = Path(tempfile.mkdtemp(prefix="rag_sizes_"))   # a throw-away index, deleted at the end
    results = {}
    try:
        store = QdrantStore(folder)
        for name, options in SETTINGS:
            r = evaluate(store, documents, questions, options)
            results[name] = {"options": options, **{k: v for k, v in r.items()}}
            print(f"{name:20} {r['chunks']:6} {r['max_tokens']:4} {r['over_limit']:4} {r['split']:5} "
                  f"{r['hit']:6.0%} {r['mrr']:5.2f} {(r['paper_hit'] or 0):6.0%} {(r['paper_mrr'] or 0):5.2f} "
                  f"{r['context_tokens']:7} {r['index_seconds']:7}  {' '.join(r['misses'])}")
        store.client.close()
    finally:
        shutil.rmtree(folder, ignore_errors=True)

    if args.save:
        path = Path("eval/results") / f"{args.save}.json"
        path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
