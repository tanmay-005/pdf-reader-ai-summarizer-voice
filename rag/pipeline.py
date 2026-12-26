"""
THE FULL BASIC RAG PIPELINE
===========================

Ties every step together:

  INDEXING (once, saved to vector_db/)        QUERYING (every question)
  Step 1 load    -> rag/loaders.py            Step 4 retrieve -> rag/retriever.py
  Step 2 chunk   -> rag/chunking.py           Step 5 generate -> rag/generator.py
  Step 3 embed   -> rag/embeddings.py
         store   -> rag/vector_store.py

Run it:   python -m rag.pipeline
Then type questions about the files in data/. Type 'exit' to quit.
Each start syncs the index with data/ (Phase 2.4): new and changed files are
indexed, deleted files removed, unchanged files skipped. Nothing to delete by hand.
The index lives in Qdrant (Phase 4.1b). To use ChromaDB or the hand-built numpy
store, run   $env:RAG_VECTOR_DB="chroma"   (or "numpy") first (PowerShell).
Search is hybrid (Phase 4.2), then a cross-encoder re-sorts the best 30
(Phase 4.3); $env:RAG_RERANK="off" switches the reranker off.
$env:RAG_REWRITE="on" lets an LLM add search queries first (Phase 4.4, off by default).
Phase 4.6b (off by default): $env:RAG_GENERAL_KNOWLEDGE="on" lets a short,
labelled general-knowledge answer follow when the documents have no answer.
Phase 5.1: /table <question> answers from the CSV/Excel tables with SQL
(for counting, comparing, sums and averages that search cannot do).
Phase 5.2: the app routes by itself: table questions go to SQL, the rest to
search. $env:RAG_ROUTING="off" always searches.
Phase 6.2: follow-up questions ("and its moons?") are rewritten into standalone
questions from the last 3 turns; /new forgets them; $env:RAG_MEMORY="off" turns it off.
Phase 6.3: the answer is printed while Gemini writes it; $env:RAG_STREAM="off" waits for all of it.
Phase 6.4: sources are marked as data (prompt injection), suspicious sources and
made-up links are reported; $env:RAG_GUARDRAILS="off" turns this off.
Phase 5.3: questions about a whole document ("Summarize the paper", "What is
each section about?") read the whole file instead of searching.
Phase 4.5: /only space_report.pdf (or a type: /only pdf) searches only there;
/all undoes it; a file name written in the question filters that question.
"""

import logging
import sqlite3
from pathlib import Path

from rag import config, log
config.stop_if_wrong()     # Phase 8.1: a wrong setting ends the app here, with a clear message
from rag.embeddings import MODEL, embed_model_key
from rag.generator import (NOT_FOUND_ANSWER, general_knowledge_enabled, generate_answer, split_citations,
                           streaming_enabled, use_fallback_model, user_message)
from rag.retriever import (SearchResult, format_source, list_files, load_or_build_store,
                           resolve_files, search)
from rag.qdrant_store import search_mode
from rag.query_rewriter import rewrite_enabled, rewrite_query
from rag.reranker import rerank_enabled
from rag import memory
from rag.documents import MAX_FILES, answer_document
from rag.guardrails import check_question, flagged_sources, guardrails_enabled, links_not_in_sources
from rag.memory import Conversation, condense, memory_enabled
from rag.router import choose_route, route_note, routing_enabled
from rag.small_talk import small_talk
from rag.table_qa import TableDB, UnsafeQuery, ask_tables, result_to_sources, run_sql
from rag.vector_store import backend_name

TOP_K = 4         # how many chunks to give the LLM
MIN_SCORE = MODEL.min_score   # ignore chunks less similar than this (Step 4); per model since Phase 4.6


class AnswerPrinter:
    """
    Phase 6.3: print the answer WHILE Gemini writes it (streaming).

    Gemini sends the answer in small pieces. feed(piece) prints each piece at
    once, so the first words appear after about a second instead of after the
    whole answer. Two details:
      - header: a line printed just before "AI:" (the SQL of a table answer).
      - "not found" is held back: while the text so far could still become
        "I couldn't find the answer ...", nothing is printed. For a table
        answer (hold_not_found=True) a "not found" is never printed, because
        the app then searches the documents instead (Phase 5.2).
    """

    def __init__(self):
        self.printed = False   # did any answer reach the screen?
        self.begin()

    def begin(self, header="", hold_not_found=False):
        self.header, self.hold, self.buffer, self.started = header, hold_not_found, "", False

    def _held(self):
        text = self.buffer.strip()
        if NOT_FOUND_ANSWER.startswith(text):   # may still become "not found": wait
            return True
        return self.hold and NOT_FOUND_ANSWER in text

    # These four write to the terminal. The web server (rag/api.py) replaces
    # them to send the same pieces to the page; the holding rules stay the same.
    def show_first(self, text):
        if self.header:
            print(self.header)
        print("\nAI: " + text, end="", flush=True)

    def show_more(self, piece):
        print(piece, end="", flush=True)

    def show_end(self):
        print("\n")

    def progress(self, message):
        """What the app does before it writes, for a whole document."""
        print(message)

    def _start(self, text):
        self.show_first(text.lstrip())
        self.started = self.printed = True

    def again(self):
        """Gemini stopped in the middle: the text so far is not the answer."""
        if self.started:
            self.show_again()
        self.header, self.buffer, self.started = "", "", False

    def show_again(self):
        print("\n\n(The server stopped in the middle of the answer. Here is the answer again:)")

    def feed(self, piece):
        """The next piece, or None = forget the text so far (generate_text())."""
        if piece is None:
            return self.again()
        self.buffer += piece
        if self.started:
            self.show_more(piece)
        elif not self._held():
            self._start(self.buffer)

    def end(self, answer):
        """After the last piece. False if the answer was held back and not printed."""
        if not self.started:
            if self.hold and NOT_FOUND_ANSWER in answer:
                return False
            self._start(answer)
        self.show_end()
        return True


def with_opening(store, results, sources):
    """
    Long-document fix (2026-12-23): when the user asks about ONE document, its
    opening (title page) is one more source, after the found ones. "Who wrote
    this?", "Which laboratory?", "When was it published?" are answered there.
    """
    if not sources or len(sources) != 1:
        return results
    source = list(sources)[0]
    text = getattr(store, "openings", {}).get(source, "")
    if not text or any(text in r.text for r in results):
        return results
    kind = Path(source).suffix.lstrip(".").lower()
    return results + [SearchResult(text=text, metadata={"source": source, "type": kind, "section": "Opening"}, score=0.0)]


def ask(store, question, k=TOP_K, min_score=MIN_SCORE, sources=None, stream=None):
    """Retrieve, then generate. Returns (answer, results) so callers can show sources.
    sources (Phase 4.5): search only these files (None = all).
    stream (Phase 6.3): an AnswerPrinter, to show the answer while it is written."""
    results = with_opening(store, search(store, question, k=k, min_score=min_score, sources=sources), sources)
    if stream is None:
        return generate_answer(question, results), results
    header = ""
    if rewrite_enabled():   # already cached by search(), so no extra LLM call
        header = f"\nSearch queries: {[question] + rewrite_query(question)}"
    stream.begin(header=header)
    answer = generate_answer(question, results, on_text=stream.feed)
    stream.end(answer)
    return answer, results


# --- When Gemini cannot answer: the best passages, with no AI answer ---
# Search (MiniLM + BM25 + Qdrant + the reranker) runs on this computer and
# needs no Gemini call. When every model's limit is used up, or Google is
# busy, the app still shows the passages that match the question best. They
# are labelled clearly: the user reads them, and nothing says "this is the
# answer" (search always finds the NEAREST chunks, even when none of them
# has the answer, so only a person or an LLM can judge them).
PASSAGES = 3                  # the best 3 chunks after reranking
PASSAGE_STATUSES = (429, 502)  # limits and busy; not a missing API key (a setup problem)


def passages_answer(store, question, error, sources=None):
    """(message, results) for a question that Gemini could not answer because
    of `error`, or None when this error is not one for passages, or search
    finds nothing good enough (MIN_SCORE)."""
    status, reason = user_message(error)
    if status not in PASSAGE_STATUSES:
        return None
    results = search(store, question, k=TOP_K, min_score=MIN_SCORE, sources=sources)[:PASSAGES]
    if not results:
        return None
    message = (f"{reason} Until then, these are the passages from your documents that match your "
               f"question best. They are not an AI answer: read them to find what you need.")
    return message, results


def pick_documents(hint, sources, files):
    """
    Phase 5.3: which files does a whole-document question mean?
      1. the filter: a file named in the question, or /only
      2. the file the router named ("the attention paper" -> NIPS-...pdf)
      3. the only file, if there is just one
    [] = not clear: the app asks the user.
    """
    if sources:
        return sorted(sources)
    if hint:
        hint = Path(hint).name.lower()
        exact = [s for s in files if Path(s).name.lower() == hint]
        close = [s for s in files if Path(hint).stem in Path(s).name.lower()]
        for found in (exact, close):
            if len(found) == 1:
                return found
    return list(files) if len(files) == 1 else []


def which_document(files, show=20):
    names = sorted(Path(s).name for s in files)
    more = f" ... and {len(names) - show} more (type /files)" if len(names) > show else ""
    names = ", ".join(names[:show]) + more
    return ("Which document do you mean? Write its name in the question (for example: "
            "\"Summarize space_report.pdf\"), or choose it first with /only <file>.\n"
            f"Files: {names}")


def answer_question(store, tables, question, k=TOP_K, min_score=MIN_SCORE, sources=None, stream=None,
                    files=None):
    """
    Phase 5.2: route first, then answer. Returns (answer, results, route, sql):
      route  "table" (answered with SQL) or "search"
      sql    the query for a table answer; for search, why the tables were not used
    Falls back to search when the table query fails, returns no rows, or its
    rows do not answer the question (then the answer step says "not found"). No
    rows usually means "not in the tables" (Uranus is in solar_system.txt,
    not in planets.csv), and the text documents may still have the answer.
    (A COUNT that finds nothing returns one row, 0, so it is not affected.)
    stream (Phase 6.3): an AnswerPrinter; a table "not found" is held back, so
    the user sees only the search answer that replaces it.
    Phase 5.3: route "document": the whole file is read (rag/documents.py);
    then sql is the file names, and results are the document's parts.
    """
    files = list_files(store) if files is None else files
    route, sql = choose_route(tables, question, sources, files=files)
    if route == "document":
        paths = pick_documents(sql, sources, files)
        if not paths:
            return which_document(files), [], "document", "which file?"
        if len(paths) > MAX_FILES:
            return (f"That is {len(paths)} files. A whole-document answer reads at most {MAX_FILES}: "
                    f"choose fewer with /only.", [], "document", "too many files")
        names = ", ".join(Path(s).name for s in paths)
        if stream is None:
            answer, results = answer_document(question, paths)
        else:
            stream.begin()
            stream.progress(f"\n(reading the whole document: {names})")   # at once: the first words can take 10 s
            answer, results = answer_document(question, paths, on_text=stream.feed, on_progress=stream.progress)
            stream.end(answer)
        return answer, results, "document", names
    if route == "table":
        try:
            columns, rows = run_sql(tables, sql)
            if rows:
                results = result_to_sources(tables, sql, columns, rows)
                if stream is None:
                    answer = generate_answer(question, results)
                else:
                    stream.begin(header=f"\n(answered from the tables) SQL: {sql}", hold_not_found=True)
                    answer = generate_answer(question, results, on_text=stream.feed)
                    stream.end(answer)
                if NOT_FOUND_ANSWER not in answer:
                    return answer, results, "table", sql
                # The rows did not answer it ("rocky" planets: the table says
                # "terrestrial"). The text documents may; one more try.
                sql = f"table rows did not answer ({sql}), searched instead"
                log.note(table="did not answer")
            else:
                sql = f"table query found no rows ({sql}), searched instead"
                log.note(table="no rows")
        except (UnsafeQuery, sqlite3.Error) as e:
            sql = f"table query failed ({e}), searched instead"
            log.problem("sql_failed", e, logging.WARNING)
            log.note(table="failed")
    answer, results = ask(store, question, k, min_score, sources, stream)
    return answer, results, "search", sql


HELP = ("Commands: /files (list files), /only <file or type> (search only there), "
        "/all (search everything), /table <question> (always use the CSV/Excel tables), "
        "/new (forget the conversation). "
        "Table questions (count, compare, sum, average) are sent to the tables automatically; "
        "questions about a whole document (summarize, what is it about, each section) read the whole file. A question can follow a command: /only pdf How many moons ...?")


def run_command(line, files, only):
    """
    Phase 4.5: handle a line that starts with '/'.
    Returns (only, question, message):
      only      the new /only filter (list of stored sources, or None = all files)
      question  the text after the command, to ask next ('' = nothing to ask)
      message   what to print
    /only reads file names and types until the first word that is neither;
    the rest of the line is the question. So '/only pdf How many moons?' sets
    the filter to the PDFs, then asks 'How many moons?'.
    """
    command, _, rest = line.partition(" ")
    command, rest = command.lower(), rest.strip()

    if command == "/files":
        names = "\n".join(f"  {Path(s).name:<28} {kind}" for s, kind in sorted(files.items()))
        return only, rest, names
    if command == "/all":
        return None, rest, "Searching all files."
    if command == "/only":
        words = rest.split()
        names = []
        for word in words:                       # take words while they name a file or type
            if resolve_files(files, [word])[1]:  # [1] = unknown names: this word is not one
                break
            names.append(word)
        if not names:
            if words:
                return only, "", f"No file or type matches '{words[0]}'. Type /files to see them."
            return only, "", "Usage: /only space_report.pdf   or   /only pdf   (several are allowed)"
        chosen, _ = resolve_files(files, names)
        question = " ".join(words[len(names):])
        return chosen, question, f"Searching only in: {', '.join(Path(s).name for s in chosen)}  (/all to undo)"
    return only, "", f"Unknown command '{command}'. {HELP}"


def print_sources(answer, results, show_scores=True, used="searched"):
    """
    Phase 6.1: list only the sources the answer cites, with their original
    numbers, so [2] in the answer is [2] in the list. The others are counted.
      - a "not found" answer used nothing: list what was searched instead
      - an answer that cites nothing: list everything, with a warning
      - a citation with no source (e.g. [7] of 4): a warning
    used (Phase 5.3): "read" for the parts of a whole document
    """
    if not results:
        return
    def line(n, r):
        score = ""
        if show_scores and r.score:          # the opening of a document has no score
            rerank = f", rerank {r.rerank_score:.2f}" if r.rerank_score is not None else ""
            score = f"  (score {r.score:.2f}{rerank})"
        return f"  [{n}] {format_source(r.metadata)}{score}"

    numbered = list(enumerate(results, start=1))
    if NOT_FOUND_ANSWER in answer:
        print("Searched (no answer in these):")
        print("\n".join(line(n, r) for n, r in numbered))
        return
    cited, not_cited, invalid = split_citations(answer, results)
    if not cited:
        print("Sources (warning: the answer cites none of them):")
        print("\n".join(line(n, r) for n, r in numbered))
    else:
        print("Sources:")
        print("\n".join(line(n, r) for n, r in cited))
        if not_cited:
            numbers = f": {', '.join(f'[{n}]' for n, _ in not_cited)}" if len(not_cited) <= 8 else ""
            print(f"  ({len(not_cited)} more {used}, not used{numbers})")
    if invalid:
        print(f"  Warning: the answer cites {', '.join(f'[{n}]' for n in invalid)}, "
              f"but there are only {len(results)} sources.")
    print_warnings(answer, results)


def print_warnings(answer, results):
    """Phase 6.4: warn about sources that try to instruct the AI, and about
    links in the answer that no source contains."""
    if not guardrails_enabled():
        return
    for n, phrase in flagged_sources(results):
        print(f"  Warning: source [{n}] ({format_source(results[n - 1].metadata)}) contains text that "
              f"looks like instructions to an AI (\"{phrase[:60]}\"). It was treated as data only. "
              f"Check this file if you did not expect it.")
    links = links_not_in_sources(answer, results)
    if links:
        print(f"  Warning: the answer contains {', '.join(links)}, which is not in the sources. Do not trust it.")


def ask_table_question(tables, question):
    """Phase 5.1: answer with a SQL query over the tables, and show the query.
    Returns the answer (None if nothing was asked), for the conversation memory."""
    if not question:
        print(f"Usage: /table Which planet has the most moons?   ({len(tables)} tables: "
              f"{', '.join(tables.sources)})\n")
        return
    stream = AnswerPrinter() if streaming_enabled() else None
    try:
        answer, results, sql = ask_tables(tables, question, stream=stream)
    except KeyboardInterrupt:
        print("\n(Cancelled. Ask again, or type 'exit'.)\n")
        return
    except Exception as e:  # no API key, no internet, rate limit hit
        print(f"Error: {user_message(e)[1]}  ({type(e).__name__})\n")
        return
    if not (stream and stream.printed):     # not streamed: print it all now
        print(f"\nSQL: {sql or '(the tables cannot answer this)'}")
        print(f"\nAI: {answer}\n")
    print_sources(answer, results, show_scores=False)
    print()
    return answer


def main():
    use_fallback_model()      # the main model's daily limit used up -> the fallback model
    print("Loading index...")
    store = load_or_build_store()
    search = search_mode() if backend_name() == "qdrant" else "dense"
    extras = (" + query rewriting" if rewrite_enabled() else "") + (" + reranking" if rerank_enabled() else "")
    extras += " + routing to tables" if routing_enabled() else ""
    extras += " + conversation memory" if memory_enabled() else ""
    extras += " + streaming" if streaming_enabled() else ""
    extras += " + guardrails" if guardrails_enabled() else ""
    extras += "; general knowledge allowed, labelled" if general_knowledge_enabled() else "; documents only"
    print(f"Ready: {len(store)} chunks indexed in {backend_name()} with {embed_model_key()} ({search} search{extras}). "
          f"Ask a question (or 'exit').")
    print(HELP + "\n")

    files = list_files(store)   # Phase 4.5: {stored source: type}, for the filters
    tables = TableDB()          # Phase 5.1: every CSV file and Excel sheet as a SQL table
    only = None                 # the /only filter: a list of stored sources, or None = all files
    conversation = Conversation()   # Phase 6.2: the last few turns, for follow-up questions

    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):    # Ctrl+C or Ctrl+Z at the prompt: quit cleanly
            print()
            break
        if question.lower() in {"exit", "quit", "q"}:
            break
        if not question:
            continue

        # Phase 6.2: /new forgets the conversation (a question can follow).
        if question.lower() == "/new" or question.lower().startswith("/new "):
            conversation.clear()
            print("New conversation: earlier questions are forgotten.\n")
            question = question[len("/new"):].strip()
            if not question:
                continue

        # Phase 5.1: /table <question> asks the tables with SQL instead of searching.
        if question.lower().startswith("/table"):
            table_question = question[len("/table"):].strip()
            problem = check_question(table_question)   # Phase 6.4
            if problem:
                print(problem + "\n")
                continue
            try:
                standalone = condense(conversation, table_question) if table_question else ""
            except KeyboardInterrupt:
                print("\n(Cancelled. Ask again, or type 'exit'.)\n")
                continue
            if standalone != table_question:
                print(f"(understood as: {standalone})")
            answer = ask_table_question(tables, standalone)
            if answer:
                conversation.add(standalone, answer)
            continue

        # Phase 4.5: filter commands. A question can follow the command on the same line.
        if question.startswith("/"):
            only, question, message = run_command(question, files, only)
            print(message + "\n")
            if not question:
                continue

        problem = check_question(question)   # Phase 6.4
        if problem:
            print(problem + "\n")
            continue
        reply = small_talk(question)         # "hi", "thanks": a fixed reply, no Gemini call
        if reply:
            print(f"\nAI: {reply}\n")
            continue

        try:
            # Phase 6.2: turn a follow-up ("and its moons?") into a standalone
            # question using the last few turns. Unchanged for a first question.
            standalone = condense(conversation, question, only=only, files=files)
            if standalone != question:
                print(f"(understood as: {standalone})")
            elif memory.last_failed():
                print("(could not use the conversation for this question: it is searched alone)")

            # A file named in the question ("... in space_report.pdf?") filters this
            # question only; otherwise the /only filter (if any) applies.
            sources = memory.files_to_search(question, standalone, files, only)
            question = standalone
            if sources:
                print(f"(searching only in: {', '.join(Path(s).name for s in sources)})")

            stream = AnswerPrinter() if streaming_enabled() else None   # Phase 6.3
            answer, results, route, sql = answer_question(store, tables, question, sources=sources,
                                                          stream=stream, files=files)
        except KeyboardInterrupt:  # Ctrl+C while waiting for Gemini: stop this question only
            print("\n(Cancelled. Ask again, or type 'exit'.)\n")
            continue
        except Exception as e:  # e.g. no API key, no internet, rate limit hit
            passages = passages_answer(store, question, e, sources)
            if passages is None:
                print(f"Error: {user_message(e)[1]}  ({type(e).__name__})\n")
                continue
            message, results = passages   # not added to the conversation: it is not an answer
            print(f"\n{message}  ({type(e).__name__})\n")
            for n, r in enumerate(results, start=1):
                print(f"[{n}] {format_source(r.metadata)}\n{r.text.strip()}\n")
            continue

        conversation.add(question, answer, results)
        streamed = stream is not None and stream.printed   # Phase 6.3: the answer is already on screen
        if route == "document":   # Phase 5.3: the whole document was read
            if not streamed:
                if results:
                    print(f"\n(reading the whole document: {sql})")
                print(f"\nAI: {answer}\n")
            print_sources(answer, results, show_scores=False, used="read")
            print()
            continue
        if route == "table":    # Phase 5.2: the router chose the tables
            if not streamed:
                print(f"\n(answered from the tables) SQL: {sql}")
                print(f"\nAI: {answer}\n")
            print_sources(answer, results, show_scores=False)
            print()
            continue
        if not streamed:
            if rewrite_enabled():   # already cached by search(), so no extra LLM call
                print(f"\nSearch queries: {[question] + rewrite_query(question)}")
            print(f"\nAI: {answer}\n")
        print_sources(answer, results)    # Phase 6.1: only the cited sources
        note = route_note(route, sql)
        if note:
            print(f"  Note: {note}")
        print()


if __name__ == "__main__":
    main()
