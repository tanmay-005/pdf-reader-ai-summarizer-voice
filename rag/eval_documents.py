"""
PHASE 5.3: EVALUATE WHOLE-DOCUMENT QUESTIONS
============================================

Three checks (eval/document_questions.json):

  routing   30 questions in many forms ("Summarize ...", "What is it talking
            about?", "tl;dr", "the crux", "each section") and look-alikes that
            must still be searched ("Summarize what the paper says about X").
            Right route? For "document": the right file ("" = not clear, the
            app must ask)?
  answers   3 requests about each test document: one line per section, exactly
            3 bullets, at most 60 words. Measured:
              coverage   parts with real text (40+ tokens) that the answer cites
              format     the number of bullets / words asked for
              cited      lines (sentences / bullets) with a citation
              bad cite   citations of parts that do not exist
              faithful   a judge LLM reads the parts and lists statements they
                         do not support (0 = faithful)
            The old way (search) is asked too, for the "before" column.
  long      the 2-step method (map-reduce) on the longest documents, with a small
            token limit, against reading everything in one call.

    python -m rag.eval_documents                       # all three
    python -m rag.eval_documents --part routing        # or answers, long
    python -m rag.eval_documents --save NAME           # eval/results/NAME.json
    python -m rag.eval_documents --model gemini-3.5-flash-lite

The full run makes about 150 Gemini calls. Use a model with a big free daily
limit (gemini-3.5-flash-lite: 500 a day). Before it starts, the script makes one
test call and stops with a clear message if the daily limit is used up.
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

from pydantic import BaseModel

from rag import config
from rag.chunking import count_tokens
from rag.documents import answer_document, document_parts
from rag.generator import NOT_FOUND_ANSWER, cited_numbers, format_sources, get_client, split_citations
from rag.pipeline import MIN_SCORE, TOP_K, pick_documents
from rag.retriever import list_files, load_or_build_store, search
from rag.router import choose_route
from rag.table_qa import TableDB

QUESTIONS = "eval/document_questions.json"
PAPER = "NIPS-2017-attention-is-all-you-need-Paper.pdf"
CONTENT_TOKENS = 40    # a part with fewer tokens is a title or an empty heading
BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


def retry(fn, *args, **kwargs):
    """Free tier: wait and try again (3 tries) on a busy or rate-limited model."""
    for attempt in range(3):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if attempt == 2:
                raise
            print(f"   (retry after {type(e).__name__})"); time.sleep(20)


class QuotaUsedUp(Exception):
    pass


def check_quota(model):
    """One small call. Stop now if the free daily limit is used up, so that a
    failed call is not counted as a wrong answer."""
    try:
        get_client().models.generate_content(model=model, contents="Say OK.")
    except Exception as e:
        text = str(e)
        if "429" in text and "PerDay" in text:
            wait = re.search(r"retry in (\w+)", text)
            raise QuotaUsedUp(f"The free daily limit of {model} is used up"
                              + (f" (it resets in about {wait.group(1)})" if wait else "")
                              + ". Try again later, or use --model with another model.")
        raise


def route_with_retry(tables, question, files):
    for attempt in range(3):
        route, detail = choose_route(tables, question, files=files)
        if not detail.startswith("router failed"):
            return route, detail
        time.sleep(20)
    # Do not count a failed call as a "search" decision: stop the test.
    raise RuntimeError(f"The router failed 3 times ({detail}). Stopped the test.")


def eval_routing(data, files):
    tables = TableDB("data")
    have_paper = any(Path(f).name == PAPER for f in files)
    rows = []
    for item in data["routing"]:
        if item["document"] == PAPER and not have_paper:
            continue
        route, detail = route_with_retry(tables, item["question"], files)
        picked = ""
        if route == "document":
            paths = pick_documents(detail, None, files)
            picked = Path(paths[0]).name if len(paths) == 1 else ""
        ok_route = route == item["route"]
        ok_file = ok_route and (item["route"] != "document" or picked == item["document"])
        rows.append({**item, "got_route": route, "got_document": picked, "route_ok": ok_route, "file_ok": ok_file})
        mark = "OK " if ok_file else "BAD"
        print(f"  {mark} {item['id']} {route:8} {picked or '-':40} {item['question']}")
    n = len(rows)
    summary = {"questions": n, "route_correct": sum(r["route_ok"] for r in rows),
               "route_and_file_correct": sum(r["file_ok"] for r in rows)}
    print(f"\nRouting: route right {summary['route_correct']}/{n}, route and file right "
          f"{summary['route_and_file_correct']}/{n}\n")
    return {"summary": summary, "rows": rows}


class Support(BaseModel):
    unsupported: list[str]   # statements of the answer that the parts do not support


JUDGE = """You check a summary of a document. You get the document's numbered parts and
the summary. List every statement of the summary that the parts do NOT support
(a fact, number, name or claim that is not in the parts, or that the parts contradict).
Wording, shortening and joining points are allowed. Return [] if all is supported."""


def judge(results, answer, model=None):
    from google.genai import types
    response = get_client().models.generate_content(
        model=model or config.get("GEMINI_MODEL"),
        contents=f"{format_sources(results)}\n\nSummary:\n{answer}",
        config=types.GenerateContentConfig(system_instruction=JUDGE, temperature=0.0,
                                           response_mime_type="application/json", response_schema=Support))
    return response.parsed.unsupported if response.parsed else ["(judge gave no reply)"]


def measure(request_id, answer, results):
    """Coverage, format and citation numbers for one answer."""
    cited, _, invalid = split_citations(answer, results)
    content = [n for n, r in enumerate(results, start=1) if count_tokens(r.text) >= CONTENT_TOKENS]
    lines = [l for l in answer.splitlines() if l.strip()]
    bullets = [l for l in lines if BULLET.match(l)]
    statements = bullets or [s for s in re.split(r"(?<=[.!?\]])\s+(?=[A-Z])", answer) if len(s.split()) > 3]
    words = len(re.sub(r"\[[\d,\s–-]+\]", "", answer).split())
    fmt = {"sections": None, "bullets": len(bullets) == 3, "short": words <= 60}[request_id]
    return {
        "coverage": len({n for n, _ in cited} & set(content)) / len(content) if content else None,
        "format_ok": fmt, "words": words, "bullets": len(bullets),
        "cited_lines": sum(bool(cited_numbers(s)) for s in statements) / len(statements) if statements else 0,
        "bad_citations": len(invalid),
    }


def eval_answers(data, store, label="answers"):
    rows = []
    for path in data["documents"]:
        if not Path(path).exists():
            print(f"  (skipped {Path(path).name}: not in the folder)"); continue
        name = Path(path).name
        for req in data["requests"]:
            question = req["question"]
            answer, results = retry(answer_document, question, [path])
            m = measure(req["id"], answer, results)
            unsupported = retry(judge, results, answer)
            # Before Phase 5.3: the same request went to search (file named in the question)
            before = ""
            if req["id"] == "sections":
                stored = [s for s in list_files(store) if Path(s).name == name]
                if stored:
                    from rag.generator import generate_answer
                    hits = search(store, f"{question} ({name})", k=TOP_K, min_score=MIN_SCORE, sources=stored)
                    old = retry(generate_answer, f"{question} ({name})", hits)
                    seen = min(1.0, sum(count_tokens(h.text) for h in hits) / sum(count_tokens(r.text) for r in results))
                    before = (f"{len(hits)} chunks = {seen:.0%} of the document seen, "
                              + ("answer: not found" if NOT_FOUND_ANSWER in old else f"answer of {len(old.split())} words"))
            row = {"document": name, "request": req["id"], **m, "unsupported": unsupported,
                   "before": before, "answer": answer}
            rows.append(row)
            cov = f"{m['coverage']:.0%}" if m["coverage"] is not None else "-"
            fmt = {None: "-", True: "yes", False: "NO"}[m["format_ok"]]
            print(f"  {name[:34]:34} {req['id']:8} coverage {cov:>4}  format {fmt:3} ({m['bullets']} bullets, "
                  f"{m['words']} words)  cited lines {m['cited_lines']:.0%}  bad cites {m['bad_citations']}  "
                  f"unsupported {len(unsupported)}  {('before: ' + before) if before else ''}")
            for u in unsupported:
                print(f"       unsupported: {u[:150]}")
    sec = [r["coverage"] for r in rows if r["request"] == "sections" and r["coverage"] is not None]
    fmts = [r["format_ok"] for r in rows if r["format_ok"] is not None]
    summary = {"answers": len(rows),
               "section_coverage": sum(sec) / len(sec) if sec else None,
               "format_ok": f"{sum(fmts)}/{len(fmts)}",
               "cited_lines": sum(r["cited_lines"] for r in rows) / len(rows) if rows else None,
               "bad_citations": sum(r["bad_citations"] for r in rows),
               "unsupported_statements": sum(len(r["unsupported"]) for r in rows),
               "answers_fully_supported": f"{sum(not r['unsupported'] for r in rows)}/{len(rows)}",
               "before": [f"{r['document']}: {r['before']}" for r in rows if r["before"]]}
    print(f"\n{label}: " + ", ".join(f"{k} {v:.0%}" if isinstance(v, float) else f"{k} {v}" for k, v in summary.items() if k != "before") + "\n")
    return {"summary": summary, "rows": rows}


def eval_long(data, store):
    """Map-reduce against one call, on the two longest test documents."""
    docs = [d for d in data["documents"] if Path(d).exists()]
    docs = sorted(docs, key=lambda d: -sum(p.tokens for p in document_parts([d])))[:2]
    small = {"documents": docs, "requests": [r for r in data["requests"] if r["id"] in ("sections", "bullets")]}
    out = {}
    for label, limit in [("one call", "60000"), ("map-reduce (limit 1500 tokens)", "1500")]:
        os.environ["RAG_DOC_TOKENS"] = limit
        print(f"-- {label}")
        out[label] = eval_answers(small, store, label)["summary"]
    os.environ.pop("RAG_DOC_TOKENS")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["routing", "answers", "long", "all"], default="all")
    parser.add_argument("--save", help="save to eval/results/NAME.json")
    parser.add_argument("--model", help="Gemini model (default: GEMINI_MODEL in .env)")
    args = parser.parse_args()
    if args.model:
        os.environ["GEMINI_MODEL"] = args.model   # the router, answers and judge all read this
    model = config.get("GEMINI_MODEL")
    try:
        check_quota(model)
    except QuotaUsedUp as e:
        raise SystemExit(str(e))
    print(f"Model: {model}")
    data = json.loads(Path(QUESTIONS).read_text(encoding="utf-8"))
    store = load_or_build_store("data", "vector_db", verbose=False)
    files = list_files(store)
    result = {"model": model}
    if args.part in ("routing", "all"):
        print("ROUTING"); result["routing"] = eval_routing(data, files)
    if args.part in ("answers", "all"):
        print("ANSWERS"); result["answers"] = eval_answers(data, store)
    if args.part in ("long", "all"):
        print("LONG DOCUMENTS"); result["long"] = eval_long(data, store)
    if args.save:
        out = Path("eval/results") / f"{args.save}.json"
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved to {out}")


if __name__ == "__main__":
    main()
