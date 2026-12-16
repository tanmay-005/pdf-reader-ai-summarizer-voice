"""
PHASE 3: EVALUATE CHUNKING
==========================

The normal evaluation cannot test chunking: its documents are short (the
longest has 107 words), so the chunker never splits anything. This one uses
two LONG documents with invented facts (eval/long_docs/), plus the normal
evaluation documents as competition (distractors), and 42 questions
(eval/chunking_questions.json).

A hit is stricter than in eval_retrieval: a retrieved CHUNK must contain the
question's evidence sentence. "Right file" is not enough for a long file.

For every chunking setting it builds a small index in memory and measures:
  chunks           how many chunks the documents became
  over limit       chunks longer than the model reads (MiniLM: 254 tokens + 2);
                   the end of such a chunk is ignored by the embedding
  evidence cut     questions whose evidence lies in a part of its chunk that
                   the embedding never saw
  hit@4 / MRR      after dense search (top 20) and reranking (best 4), as in the app
  dense hit@4      without the reranker
  head@1           Phase 3.2: questions whose evidence does not name its subject
                   (only the heading does), found at rank 1
  paper / p.MRR    hit@4 and MRR on the 18 questions about the research paper
                   "Attention Is All You Need" (only if the PDF is in data/)

    python -m rag.eval_chunking
    python -m rag.eval_chunking --save NAME      # eval/results/NAME.json
No Gemini calls (retrieval only), so it is free and repeatable.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rag.chunking import chunk_documents, count_tokens
from rag.embeddings import embed_query, embed_texts, max_tokens
from rag.evaluation import load_eval_documents
from rag.loaders import load_file, load_markdown
from rag.reranker import rerank
from rag.retriever import SearchResult

QUESTIONS = "eval/chunking_questions.json"
PAPER_QUESTIONS = "eval/chunking_questions_paper.json"   # used only if the paper is in data/
LONG_DOCS = "eval/long_docs"
CANDIDATES, TOP_K = 20, 4

# (name, chunk options, split Markdown at headings?). Each Phase 3.2 line adds ONE change.
T = dict(unit="tokens", chunk_size=230, overlap=46)
SETTINGS = [
    ("words 200/40 (before)", dict(unit="words", chunk_size=200, overlap=40), False),
    ("tokens 230/46 (3.1)", T, False),                                     # same size as words 200 on prose
    ("tokens 254/50", dict(unit="tokens", chunk_size=254, overlap=50), False),   # the most the model reads
    ("3.2 + split .md", T, True),                                          # one Document per Markdown section
    ("3.2 + heading path", {**T, "headings": True}, True),                 # the path starts every chunk
    ("3.2 + paragraphs", {**T, "headings": True, "paragraphs": True}, True),
    ("3.2 paragraphs only", {**T, "paragraphs": True}, False),
    # Small chunks: now a section is longer than one chunk, so later chunks
    # lose their heading. This is where the heading path should matter.
    ("small 100/20", S := dict(unit="tokens", chunk_size=100, overlap=20), False),
    ("small + split .md", S, True),
    ("small + heading path", {**S, "headings": True}, True),
    ("small + paragraphs", {**S, "headings": True, "paragraphs": True}, True),
]


def normal(text):
    return " ".join(text.lower().split())


def evidence_phrases(question):
    """Phase 3.3: the evidence sentence, plus "also": other places in the
    document that state the SAME fact (the paper gives 28.4 BLEU in the
    Abstract and in section 6.1). A chunk with any of them is a hit."""
    return [normal(e) for e in [question["evidence"], *question.get("also", [])]]


def paper_file():
    """The research paper (not in the repository): its path if it is in data/, else None."""
    path = Path(json.loads(Path(PAPER_QUESTIONS).read_text(encoding="utf-8"))["document"])
    return path if path.exists() else None


def load_documents(split_md=True):
    files = sorted(Path(LONG_DOCS).iterdir()) + [Path("data") / f for f in sorted(load_eval_documents())]
    files += [paper_file()] if paper_file() else []
    return [d for f in files
            for d in (load_markdown(str(f), split_md) if f.suffix == ".md" else load_file(str(f)))]


def evaluate(documents, questions, options):
    chunks = chunk_documents(documents, **options)
    texts = [c.text for c in chunks]
    vectors = embed_texts(texts)
    limit = max_tokens() - 2
    sizes = [count_tokens(t) for t in texts]

    rows = []
    for q in questions:
        evidence = normal(q["evidence"])
        holders = [i for i, t in enumerate(texts) if evidence in normal(t)]
        # Did the embedding see the evidence? Only the first `limit` tokens count.
        # (MiniLM ignores case, so the lower-case text has the same tokens.)
        seen = any(count_tokens(normal(texts[i])[:normal(texts[i]).find(evidence) + len(evidence)]) <= limit
                   for i in holders)
        scores = vectors @ embed_query(q["question"])
        best = np.argsort(-scores)[:CANDIDATES]
        dense = [SearchResult(texts[i], chunks[i].metadata, float(scores[i])) for i in best]
        reranked = rerank(q["question"], list(dense), TOP_K)

        phrases = evidence_phrases(q)

        def rank(results):
            for n, r in enumerate(results, start=1):
                if any(e in normal(r.text) for e in phrases):
                    return n
            return None
        rows.append({"id": q["id"], "needs_heading": q.get("needs_heading", False), "rank": rank(reranked), "dense_rank": rank(dense[:TOP_K]),
                     "candidate": rank(dense) is not None, "evidence_seen": seen,
                     "evidence_split": not holders})
    n = len(rows)
    paper = [r for r in rows if r["id"].startswith("pa")]
    return {
        "paper_hit": sum(r["rank"] is not None for r in paper) / len(paper) if paper else None,
        "paper_mrr": sum(1 / r["rank"] for r in paper if r["rank"]) / len(paper) if paper else None,
        "chunks": len(chunks),
        "median_tokens": int(np.median(sizes)), "max_tokens": max(sizes),
        "over_limit": sum(s > limit for s in sizes),
        "evidence_cut": sum(not r["evidence_seen"] for r in rows if not r["evidence_split"]),
        "evidence_split": sum(r["evidence_split"] for r in rows),
        "hit": sum(r["rank"] is not None for r in rows) / n,
        "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
        "dense_hit": sum(r["dense_rank"] is not None for r in rows) / n,
        "in_top20": sum(r["candidate"] for r in rows) / n,
        "misses": [r["id"] for r in rows if r["rank"] is None],
        "needs_heading_rank1": f"{sum(r['rank'] == 1 for r in rows if r['needs_heading'])}"
                               f"/{sum(r['needs_heading'] for r in rows)}",
        "questions": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", help="save to eval/results/NAME.json")
    args = parser.parse_args()

    questions = json.loads(Path(QUESTIONS).read_text(encoding="utf-8"))["questions"]
    if paper_file():
        questions += json.loads(Path(PAPER_QUESTIONS).read_text(encoding="utf-8"))["questions"]
    else:
        print(f"(the research paper is not in data/, so its questions are skipped; see {PAPER_QUESTIONS})")
    print(f"{len(questions)} questions; the model reads {max_tokens()} tokens\n")
    print(f"{'setting':24} {'chunks':>6} {'median/max tok':>14} {'over':>5} {'cut':>4} {'split':>5} "
          f"{'hit@4':>6} {'MRR':>5} {'dense':>6} {'top20':>6} {'head@1':>6} {'paper':>6} {'p.MRR':>5}  misses")
    results = {}
    for name, options, split_md in SETTINGS:
        r = evaluate(load_documents(split_md), questions, options)
        results[name] = {"options": options, "split_md": split_md, **r}
        print(f"{name:24} {r['chunks']:6} {r['median_tokens']:>6}/{r['max_tokens']:<7} {r['over_limit']:5} "
              f"{r['evidence_cut']:4} {r['evidence_split']:5} {r['hit']:6.0%} {r['mrr']:5.2f} "
              f"{r['dense_hit']:6.0%} {r['in_top20']:6.0%} {r['needs_heading_rank1']:>6} "
              f"{(r['paper_hit'] or 0):6.0%} {(r['paper_mrr'] or 0):5.2f}  {' '.join(r['misses'])}")
    if args.save:
        path = Path("eval/results") / f"{args.save}.json"
        path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
