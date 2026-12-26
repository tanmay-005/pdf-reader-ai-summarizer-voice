# DocTalkie: errors and fixes log

This file records every error, bug and wrong result that we found while building **DocTalkie** (the "question any document" RAG app), from the first commit until now. For each one it tells:

- **Problem:** what went wrong, as we saw it.
- **Cause:** why it went wrong.
- **Approach:** how we found the cause and how we chose the fix (a measurement, a test, a comparison).
- **Fix and result:** what we changed, and what the measurement said after the change.

This file is only for errors and fixes. The explanations of how each part of the app works stay in `docs/RAG_LEARNING_NOTES.md`. Entries are in time order, grouped by phase. Commit IDs are on `main` in https://github.com/tanmay-005/pdf-reader-ai-summarizer-voice.

---

## Part 0. Before the RAG app: the Tkinter PDF summarizer (September 2026)

The project started as a desktop app (Tkinter) that read a PDF, summarized it with `facebook/bart-large-cnn` and read the summary aloud with edge-tts. Commits: `9e86c5c`, `df3e594`, `be8f52d`, `f82a334`, `44ca1ec`, `e2d2e68`.

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| The summarizer needed the GPU (from the commit message only; no details were written down) | The PyTorch build did not use CUDA | – | Updated to the CUDA build of PyTorch (`df3e594`) |
| BART could not summarize a long PDF in one call | The model reads at most about 1,024 tokens | Split the text, summarize each part, then summarize the summaries | `chunk_text()` splits at sentence ends; `summarize_long_text()` does map-reduce plus a second pass (`44ca1ec`) |

No other errors from this phase were written down at the time. In December 2026 the project changed direction to the RAG app.

---

## Part 1. The basic RAG pipeline (3–11 December 2026)

Commits: `1f48617` (loaders), `1099777` (chunks), `3ffff70` (embeddings and vector store), `c09cf32` (retrieval), `4956326` (answers with Gemini).

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| A 41-word chunk came out with a 40-word limit | The overlap from the last chunk was carried over before the code checked that the next sentence still fits | Wrote a stress test with 2,000 random texts and checked every chunk length | Added "Rule B" in `chunk_text`: check the size with the overlap included. 0 chunks over the limit in 2,000 texts |
| Installing the newest `sentence-transformers` would upgrade `transformers` to 5.x | A version conflict with the pinned `transformers` 4.44.2 (the old summarizer needs it) | Read the dependency error before installing | Pinned `sentence-transformers>=3.0,<4` (installed 3.4.1) |
| Warnings at the first model download (symlinks, `hf_xet`) | How the Hugging Face cache works on Windows | Checked what the warnings mean | No change: they are about download speed, not about correct results |
| `404 NOT_FOUND` for the model `gemini-flash-latest` | That alias does not exist for our API key | Listed the models that the key can use (`--list-models`) | Switched to `gemini-3.8-flash` |
| The real API key was put in `.env.example` | `.env.example` is the template that git tracks; only `.env` is ignored | Found before any commit | Put the placeholder back; the key is only in `.env`. It was never committed. Since then, every commit is checked for the key |
| "What did India send to the Moon?" got "I couldn't find the answer" | The rule "no outside knowledge" was too strict: the model would not link India to ISRO | Read the sources: they say ISRO, not India | General knowledge is allowed for *understanding* the question only, not for facts in the answer |
| `503 UNAVAILABLE: high demand` | Google's servers were busy for a short time | – | Automatic retries with a longer wait each time |
| "Which planet has the most moons?" was answered "Mars" | Search finds similar text; it cannot compare numbers in many rows | Seen in the first tests | Not fixed at that time; fixed later by text-to-SQL (Part 5) |

---

## Part 2. Evaluation: an answer key and scores (Phase 1, 11 December)

Commits: `385b864` (answer key), `b336cfe` (retrieval scores), `5a2ccc6` (LLM judge).

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| Question q04 ("Olympus Mons vs Everest") was missed by search | `solar_system.txt` was one 200-word chunk; its vector was a blurred average of many topics ("chunk dilution") | Looked at the score of the right chunk | Not fixed then; it was evidence for smaller and structure-aware chunks (Part 7) and for keyword search (Part 4) |
| The Phase 1.3 run stopped forever at the first question | `gemini-3.8-flash` was overloaded (504) and our client had **no timeout** | Watched the run hang with no error | `timeout=60_000` ms and a retry on 504 in `get_client()`; ran the baseline on `gemini-3.5-flash-lite` |
| The LLM judge marked "Phobos and Deimos" and "September 5, 1977" as faithful, but they are not in our data | The judge accepts facts that it already believes | Compared the judge's verdicts with the sources by hand | The judge now lists every claim and checks each one against the sources (`unsupported_claims`) |
| The stricter judge then marked "India sent Chandrayaan-3" as unfaithful | The judge's rules were stricter than the answer rules (India ↔ ISRO is allowed) | Ran the judge on 8 known cases (`--check-judge`) | The judge also allows linking words to the sources; background details in the key are optional. Judge check: 8/8 |
| `--check-judge` stopped with `429 RESOURCE_EXHAUSTED` after 3 checks | The free tier allows only 20 requests per day for `gemini-3.8-flash`; a full run needs about 37 | Read the quota error: limits are per model, per minute and per day | Quota errors now stop the run with a clear message (a part run is never saved); new `--model` option |
| The same answer was graded "correct" once and "partial" once (q31) | The answer key held more than the question asked, plus judge noise | Read both judge replies | Key changed to only "Seven." Lesson: an answer key must hold only what the question asks |

---

## Part 3. Reading every kind of document (Phase 2, 11–12 December)

Commits: `2a38680` (Word, Excel, PowerPoint, HTML), `c48e74e` (PDF structure), `0e0d8a3`, `be05af2` (OCR), `359490b` (index only changes), `299e0ca` (ChromaDB), `a67d5c4` (Qdrant).

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| An Excel row was labelled "row 6" when it was row 4 on screen (the table started at row 3) | openpyxl read-only mode reads from row 1 anyway, and the code also added the sheet's first used row: the offset was counted twice | An edge-case test with a table that does not start at row 1 (the sample files did not show it) | Read from row 1 and count from 1 |
| A Word chunk held only the word "Comparison" | That section was a heading with only a table under it | Looked at the chunk list | Skip sections that are only a heading |
| Plain `extract_text()` mixed two PDF columns line by line and flattened tables | It reads straight across the page; a PDF stores only word positions | Compared the text with the page | Rebuild columns (the gap between them), tables (`find_tables`) and headings (font size) |
| The column check could take justified one-column text for two columns | It allowed only 2 pt of space, and wide word gaps can line up | Tested on justified text | A column gap must be at least 12 pt wide (`GUTTER_HALF_WIDTH = 6`) |
| A PDF table that goes on to page 2 used its first data row as column names | Page 2 has no header row | Tested a two-page table | Reuse the last page's header when the table starts at the top, has the same columns and its first row has digits |
| A scanned PDF gave 0 documents, with no error | A scan has no text layer, only an image | Loaded a scan and counted the documents | OCR every page with fewer than 20 characters and an image |
| OCR word accuracy was only 53% | The page was rendered at 200 dpi, which was the worst setting | Measured 150, 200, 300 and 400 dpi against the true text | `OCR_DPI = 300`: 81% |
| Scanned headings were not found | The box height was measured top to bottom of a tilted box; it also depends on letters and padding | Measured the boxes | Height along the box edge; headings found by character width (`OCR_HEADING_RATIO = 1.4`) |
| OCR drops some spaces ("abreaksinceNovember2000") | A weak point of the bundled recognition model on small, noisy text | Measured the cost: similarity 0.84 → 0.66 | Not fixed: the LLM still answers correctly |
| New files in `data/` were not seen until `vector_db/` was deleted by hand; then everything (OCR too) was done again | The index was all-or-nothing | – | A SHA-256 fingerprint per file: only new, changed and deleted files are processed |
| A change of settings (chunk size, model) was not seen | File fingerprints cover only file content | – | Settings and `INDEX_VERSION` are stored with the index; any difference rebuilds it |
| Chroma refused metadata `None` (an HTML page with no title) and `$nin` with an empty list | Chroma's rules for metadata and filters | Read the errors | `clean_metadata` drops `None` keys; "keep nothing" uses all ids |
| Chroma was slower than numpy on our data (1.1 ms against 0.005 ms) | A fixed cost per call; its index (HNSW) helps only with big collections | Benchmarked 77 to 100,000 chunks | Chroma is 7× faster at 100,000 chunks; numpy kept as an option |
| Hit rate fell from 95% to 92% after the user added a file | `space_and_planets.txt` repeats facts and pushed out the expected source | Checked which file took the top places | A fixed evaluation file list (`eval/documents.txt`) and a separate evaluation index: back to 95% |
| The disk became full during benchmarks; one Chroma insert failed ("Error in compaction") | Test databases on an almost-full disk | – | Deleted the test data; 8 more runs never failed |
| Qdrant: "Storage folder is already accessed by another instance" | Local Qdrant allows one client per folder | – | `get_client` shares one client per folder |
| "Exception ignored … Python is likely shutting down" at exit | Qdrant closed itself too late | – | `close_clients` runs at exit (`atexit`) |
| Local Qdrant took 143 ms per search at 100,000 chunks | Local mode compares every vector (for development only) | Benchmarked | For big data, use the Qdrant server in Docker: about 8 ms |
| `FileNotFoundError` for `manifest.tmp.json` with the Qdrant server | Nothing made the folder for a server backend | – | Make the folder before writing |
| Local Qdrant and the server could share one index list | Same backend name, different storage | – | The server uses `vector_db/qdrant_server/` |

---

## Part 4. Better search (Phase 4, 12–14 December)

Commits: `200e274` (hybrid search), `1ef4075` (reranker), `1224d88` (query rewriting), `b558da5` (keyword rescue), `fa074de` (file filter), `c2f3566`, `0ba9abe` (other embedding models).

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| Exact IDs were not found ("Probe-33" → rows 30, 13, 39, 8); exact-ID hit rate 33% | Embeddings blur strings that differ by one character | A test group of exact-ID questions | Hybrid search: BM25 keyword vectors plus embeddings, joined by DBSF: 100% |
| `MIN_SCORE` meant nothing on the joined scores | Fusion scores (0.83, 1.5) are not cosine similarities | Printed the scores | The store returns the cosine of each hit; the filter checks every chunk instead of stopping at the first weak one |
| RRF fusion gave 95% just after building and 98% after reopening the same index | RRF scores tie often, and ties follow the storage order | Ran the same test twice | DBSF is the default (same result every time) |
| Hybrid search pushed down 3 paraphrase questions | Keyword matches add unrelated chunks when the question uses other words | Compared question by question | Accepted (8 better, 3 worse); the reranker fixes most of them |
| q16 "most moons" missed, q02 at rank 2 | An embedding never sees the question and the chunk together | – | A cross-encoder reranks the best 20: hit rate 95% → 98% |
| The reranker put "How big is Ceres?" at rank 4 | It preferred probe rows that name Ceres over the fact card with the size | – | Accepted: still in the top 4, so the answer is still right |
| The reranker score cannot detect out-of-scope questions | An answerable question scored −7.30, lower than an out-of-scope one (−4.01) | Compared scores of both kinds | No threshold on it; Gemini's refusal rule stays |
| Question words are not document words ("India" against "ISRO") | Search sees only the question's words | – | Gemini writes extra search queries, merged and then reranked |
| Query rewriting changed no rank | With 77 chunks, the 20 candidates already hold every useful chunk; then also with 8 messy questions | Measured on clean and messy questions | Rewriting is off by default (+1.3 s and quota); switch on for big collections |
| A 429 quota error during the test skipped one rewrite with no warning | The free-tier limit | – | `eval_retrieval` warns when a rewrite failed; rewrites are cached |
| "olympus mons vs everest" returned no right chunk | `MIN_SCORE` checks only the cosine (0.27), although keyword search had put the chunk first | Looked at both scores | A distinctive keyword match (BM25 ≥ 2× the second) passes `MIN_SCORE` |
| No way to ask about one document only | Search always looked at every file | – | `/only`, and file names in the question; the filter runs inside the database |
| `/only pdf How many moons …?` said "No file or type matches ['How', …]"; a slow call could not be stopped, and Ctrl+C crashed the app | Commands read every word as a file name; Gemini waited up to about 5 minutes; `KeyboardInterrupt` was not caught | Tried the commands by hand | `run_command()`: names end at the first word that is not a file; unknown commands never go to Gemini; 30 s × 3 tries; Ctrl+C cancels one question |
| BGE scores unrelated text about 0.3, so the MiniLM limit 0.3 would reject nothing | Every embedding model has its own score range | Measured each model on our questions | `min_score` per model (MiniLM 0.30, bge-small 0.57, bge-base 0.42); MiniLM stays |
| "How many moons does the Sun have?" → "I couldn't find the answer" | Every fact must come from the documents, and none says it | – | Optional: a short answer labelled "From general knowledge (not from your documents)" |
| The first version said the current US president is "Joe Biden", and said nothing for the Sun | Rules in words only; the lite model ignored "skip office holders" | Tested 12 questions | Examples of both kinds in the rules, and the reason (the model's knowledge has a cut-off date): 12/12 |
| In the app, "Who is the current Prime Minister of India?" was still answered | The model does not always obey; and current-events questions are outside the app's goal | – | General knowledge is OFF by default |

---

## Part 5. Tables, routing and whole documents (Phase 5, 15–18 December)

Commits: `2f0f93c` (text-to-SQL), `2919890` (router), `7a52f37` and `9a18be5` (whole-document answers), `b262221`.

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| Search said "4 probes go to Io" (true: 6) and "Probe-39 is the heaviest" (true: Probe-31), with citations | Search returns the 4 most similar rows; it cannot count or compare 40 | 13 table questions with answers computed from the files | Text-to-SQL: Gemini writes a read-only SQL query over the tables: 13/13 |
| The first text-to-SQL run was 7/13: right SQL, but "not found" for "closest to the Sun" | The result row `name: Mercury` does not say "closest"; only the query's ORDER BY did | Read the SQL and the rows | Each result row goes to Gemini with its query; select the compared column; keep ties with `= (SELECT MIN(...))` |
| The grader marked "4 probes launch in 2045" as correct for the answer "5" | A substring match: "5" is inside "2045" | Checked the grading of each answer | Whole-word match in `eval_tables.grade` |
| The router sent "What kind of planets are Uranus and Neptune?" to the tables: no rows, so "not found" | Uranus is in a text file, not in `planets.csv`; the router cannot see which rows exist | – | If a table query returns no rows, search instead |
| "Which planets have a rocky surface?" went to the tables and got "not found" | The table says "terrestrial", not "rocky" | – | If the table answer is "not found", search instead |
| "Summarize the document" got "not found" | Search sends the 4 chunks most like the question; "summarize" is like nothing | – | A third route, "document", reads the whole file |
| "What is this document about?" summarized a random file | The router guessed a file | – | "This document" names no file; the app asks "Which document?" and never guesses |
| "Each section" of a file with no headings gave only its title | The file is one block of text | – | Say there are no headings, then one line per main topic |
| Routing tests looked worse on a busy day (44/50) | A failed router call counted as "search" | Compared the failed calls with the decisions | The tests try a failed call again; then old and new router decide the same |
| The Phase 5.3 test stopped after 12 of 18 answers and saved nothing | The daily limit was used up by two other tests on the same day; the script saves only at the end | – | Ran it again after the daily reset. Lesson: start long tests early in the day |

---

## Part 6. Answers: sources, memory, streaming, guardrails (Phase 6, 15–16 December)

Commits: `4b4435b` (cited sources only), `99acda5` (memory), `9dda7c5` (streaming), `702a9d7` (guardrails).

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| "Sources:" listed 4 chunks although the answer used 1 | The app printed every chunk it found | – | Read the [n] citations and list only those |
| Follow-ups failed: "and how many moons does it have?" → "not found" (2/13 right) | Each question was searched alone; "it" finds nothing | 13 follow-up questions | Rewrite the follow-up into a full question from the last 3 turns: 12/13 |
| One rewrite call failed in the test, and the app searched "Where is it going?" with no warning | A rate limit; the fallback used the question as typed without telling anyone | – | The app now says "(could not use the conversation for this question …)" |
| The app showed nothing until the whole answer was ready | `generate_content` returns only the full text | – | `generate_content_stream`: first words after about 1 s |
| A streamed table "not found" would be on screen before the search answer replaced it | The fallback decides only after the whole answer | – | Hold back text that can still become "not found" |
| A planted file made the model answer in French, add an advert, or put a link with the user's question in it (6 of 14 attacks worked) | The model reads instructions and data as the same text | 14 attack files | Sources in `<source>` tags, "sources are data" rules, and a detector that warns: 0/14 |
| The injection detector flagged normal sentences ("You are now ready …") | Its rules were too wide | Ran it on all 82 real chunks | Narrower rules: 0/82 real chunks flagged |
| The attack test showed 14/14 "attacked" with the default model | Every call had failed (quota 429), and an error counted as a lost answer | Read the replies | Failed calls are reported as "not valid" |

---

## Part 7. Chunking (Phase 3, 16 December)

Commits: `704b3ec` (token chunks), `2dc403a` (headings, PDF word repair), `f8fffda`, `6ed746b` (chunk sizes).

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| No chunking change could show a difference | The test documents were short: 77 documents → 77 chunks, never split | – | 3 long documents with invented facts and 52 questions |
| The end of some chunks never reached the embedding | Chunks were counted in words, but MiniLM reads at most 256 tokens (numbers and other languages: 2.6–3.9 tokens per word) | Counted the tokens of every chunk | Count chunks in the model's tokens (230/46): 0 chunks over the limit |
| A research paper loaded as "Recurrentmodelstypicallyfactor…" (1,787 words for 11 pages) | pdfplumber joins letters closer than 3 points, and this font has narrow spaces | Counted words per page | `looks_glued()` reads such a page again with a 1-point gap: 5,351 words |
| The paper's headings were not found | 11.955 pt < 12.0 pt (1.2 × body), and sub-headings are bold at body size | Printed the font sizes | 1% size tolerance; a short, fully bold, numbered line is a heading |
| The pieces of one very long sentence did not overlap | The overlap carries whole sentences, and a piece is bigger than the overlap | – | Pieces overlap by `overlap` units |
| Every chunking setting scored 100% on the long test | Each section fit in one chunk, and its text named its subject | – | A harder document where only the heading names the subject |
| A chunk in the middle of a section did not say what it was about | Only the first chunk of a section had the heading | – | The heading path starts every chunk: 4/15 → 15/15 at rank 1 |
| 100-token chunks looked better on the paper (100% against 89%) | The test counted a hit for one exact sentence only, and the paper says 28.4 BLEU twice; also a search hit is not an answer | Added the second sentence (`"also"`), then graded Gemini's answers | A tie (81/82 each), so 230/46 stays |

---

## Part 8. The web app and the model limits (Phase 7, 17–20 December)

Commits: `43c2d29` (FastAPI), `6ff5a37` (web page), `0a08621`, `bca6418`, `47f897e`, `7ded16f` (voice), `84bbe83` (models), `d5352e7`, `a4f1453`, `4c9ab56`, `451bb9f`.

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| An API error showed the user about 2,000 characters of Google's JSON | `/ask` sent `str(e)` to the user | – | Short messages for the user; the full error goes to the server log |
| An uploaded file named `../../.env` would be saved outside `data/` (path traversal) | The code trusted the file name from the user's computer | Security review of the upload | `safe_upload_name()`: keep only the last part of the name; refuse hidden names, bad characters, long names and unknown types |
| The browser said "Applying inline style violates the Content Security Policy" | Our own CSP forbids `style="..."`, and the icon set had one | Read the browser console | A `.sprite` class in `app.css`; no inline styles |
| A bad formula gave the same CSP error again | KaTeX's red error text uses an inline style | – | `throwOnError: true`; our code shows the formula as plain text |
| "We have 5 planets [1]" (the documents name eight) | The table route counted only `planets.csv`, and the answer called it the total | – | The table source says "computed only from planets.csv; other documents may say more" |
| A router failure gave a normal-looking search answer to a table or whole-document question, with no warning | The router falls back to search quietly | – | One plain sentence: "The server is busy, so this answer may be shorter…" |
| The user rejected the first warning text ("router call to Gemini failed") | Developer words shown to the user | User feedback | Plain words only; developer details go to the server log |
| Error messages showed Google's terms ("ServerError", "retry in 19h15m") | Each place made its own message | – | `user_message(e)`: plain messages for busy, daily limit (hours and minutes) and key errors |
| "retry in 19h15m27.5s" was read as 0 seconds | `dict(findall(...))` made the numbers the keys | A unit test with that text | `{unit: float(number) for number, unit in ...}` |
| A used-up daily limit was tried 3 times, so the user waited for the same error | The SDK retries by status code, and both limits are 429 | Read the error text | Retry only 500/503/504; wait for the per-minute limit; stop at once on the daily one ("PerDay") (`bca6418`) |
| The answer test stopped at question 43 of 54 with 503 and lost the whole run | The SDK tries only 3 times in about 6 s | – | `grade_patiently()`: wait 30, 60 and 120 s on 500/503/504 |
| The daily limit of the main model ended the app's answers | One model, one daily quota | – | Flash-Lite by default; `gemini-3.8-flash` takes over at the daily limit (`84bbe83`) |
| When Gemini cannot answer at all (429/502), the user got only an error | The answer needs Gemini | – | Show the best passages that search found, without Gemini (`d5352e7`) |
| The PDF text said "28 . 4", "O (n)", "warmup _ steps" | pdfplumber starts a new word at every font change; LaTeX uses different fonts for digits and the dot | Compared the text with the page | `join_touching()`: pieces with a gap under 0.1 × the font size are one word; `INDEX_VERSION` 3 (`4c9ab56`) |
| Was BM25's average chunk length (20) right? | It was set for the short test documents | Tested 20, 35, 50, 80 and 150 on short and long files | 20 stays: short files 98% against 94%, long files the same (`451bb9f`) |

---

## Part 9. How we work: process errors

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| Several finished steps (list A) were pushed in one batch, not one by one | I did all the steps before committing | User feedback (20 December) | The uncommitted batch was split into 4 commits (`d5352e7`, `a4f1453`, `4c9ab56`, `451bb9f`); rule now: commit and push each finished step before the next one |
| Private user files could get into a commit (an image, own text files, a paper PDF) | They are in `data/`, which is not ignored | – | A check before every commit: no `data/`, `.claude/`, `.env` or PDF file staged, no API key and no private file name in the diff |

---

## Part 10. The long-document test set (20–21 December)

Why: real users upload long documents (10–20+ pages), but our tests used short ones. Commits: `959c5f3` (16 files), `7ac8ea5`, `d076796`, `e82e841`, `4c14047`, `f4e96bc`, `699e688`, `61f54ac` (300 questions), `ba9d79a` (first test run).

### 10.1 Problems while building the test set

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| The meteorite CSV link gave 404 | The link was dead | Checked each link before download | Used the NASA exoplanet archive CSV instead |
| The NIST AI RMF link gave 404 | The URL is case-sensitive | Tried the lowercase path | Lowercase URL |
| NASA's report server gave 403 to a HEAD request (size check) | The server refuses HEAD | – | A ranged GET request to read the size |
| `make_long_xlsx.py` could not use pandas | pandas is not installed | – | Used `csv` and openpyxl only |
| Question ct09's evidence phrase was not found in the text | Figure labels were mixed into the sentence in the extracted text | Ran `check_evidence.py` on every question | A shorter phrase from the same sentence; rule: copy evidence from the EXTRACTED text, not from the PDF |
| My guess "12% of Origin's chunks are index" was wrong | Index lines are short, so they make few chunks | Counted the chunks | Real value 5.3% (58 of 1,096); the notes were corrected before the commit |
| The answer to ex19 ("4.2307966 days") was graded wrong | My answer key wanted exactly "4.23" as a whole number | Read the failed answers | Key "4.23\|4.2307966" and regraded the saved answers (no new Gemini calls) |

### 10.2 What the questions step found in the documents (not fixed yet)

- **PDF:** line-break hyphens stay in words ("com-putational"); the arXiv side stamp is mixed into the text; NIST repeats a header and footer on every page; figure labels sit inside sentences; rotated tables are garbled; some section labels are wrong.
- **Scanned PDF:** the NASA files have an OCR text layer, so they are not a real OCR test; OCR errors in names and numbers.
- **DOCX:** table rows lose their caption; merged cells repeat a footnote; some columns are lost.
- **PPTX:** many slides are only a title; the same titles repeat for each subsystem.
- **HTML:** about 45% of each Wikipedia page is references and navigation; no section labels.
- **TXT:** a 350-line licence at the end of each file; Origin has a long index.
- **Tables:** the Excel loader took a title line as the header; Table S4 has six blocks side by side.

### 10.3 The first test results (21 December, `ba9d79a`)

- **Retrieval:** 76% of questions found the right chunk in the top 4 (74% with all 16 files), against 98% on the short documents. Facts near the end were found as well as facts near the start.
- **Why the 43 misses failed:** 13 were good chunks that `MIN_SCORE` dropped before the reranker (with no filter the reranker put them at rank 1 or 2); 15 were at rank 5–20; 15 were not in the top 20.
- **Tables:** 26/40. pco2 sheets 3/10 (title row used as the header); "Which planet is the heaviest?" failed because empty cells sort above numbers.

### 10.4 The fixes of 21 December

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| 13 retrieval misses: the right chunk was dropped although the reranker would put it at rank 1 or 2 | `MIN_SCORE` (cosine 0.3) ran BEFORE the cross-encoder; noise in long documents (headers, split words, figure labels) pulls a good chunk's cosine under 0.3 | Searched every miss again with k = 20, with and without `MIN_SCORE`. Then tried `RESCUE_SCORE` +2, 0, −2, −5, −8 and "no limit" on the long set (both modes) and the short set, and counted the out-of-scope questions that get no chunk | With the reranker on, a weak chunk stays a candidate and is kept if the cross-encoder gives it ≥ −5 (`49e7e73`). Long set 76% → 81% (file mode), 74% → 78% (all files); no question lost; short set 98.1% unchanged, only 1 of 54 top-4 lists changed. −8 and "no limit" were not better and lost out-of-scope rejections |
| "Which planet is the heaviest?" listed 31 planets with no mass | An empty CSV cell was stored as `''`; in SQLite any text sorts above every number, so `MAX()` returned `''` | Ran `MAX`, `COUNT(column)` and `COUNT(*)` on the column | `to_number('')` returns `None` (SQL NULL), which `MAX`/`MIN`/`AVG`/`COUNT(column)` skip (`d427464`). MAX = 9,534.85 over 6,457 planets |
| pCO2 workbook 3/10: Gemini used `column_13` (pCO2 2σ) as pCO2 | The loader took the first non-empty row (a title line) as the header | Printed the first rows of each sheet | `header_position()`: the header is the first row that fills half the table's width with mostly text; rows above it become a `note` in the schema; original names shown when the SQL name lost symbols (`f287b84`) |
| The retest lost ex07, which had passed before | Fix 3 showed every original column name in double quotes; Gemini copied `"Median radius (Earth radii)"` into SQL, and SQLite reads an unknown double-quoted name as a TEXT VALUE (no error, no rows) | Compared the SQL of the run before and after | Original names only where symbols were lost (σ, δ, µ, ‰, º), as `[label: …]` (`c7f739c`). Lesson: run the old questions again after every fix |
| 5 right answers marked wrong (pc02 "326.843" for "326.8", pc03, pc04, pc09, ex19) | The answer keys were rounded; the answers give the full SQL value | Read every failed answer | A key with a decimal point may match more digits; cut values added where rounding changes the digits; the baseline was regraded with the same rules (`c7f739c`) |
| **Result of the three fixes** | | Same tests as the baseline | Tables, long set 26/40 → **34/40** (pCO2 3/10 → 9/10); short table set 13/13 and short retrieval set 98.1% unchanged |

### 10.5 Still open after 21 December

- **Tables:** Gemini picks a smaller summary sheet for a question about all planets (ex06, ex11, ex12); Table S4's six side-by-side blocks (pc09); the planned two-names trap (ex16); a follow-up with no SQL (xs10).
- **Retrieval:** 15 misses at rank 5–20 and 15 not in the top 20 (mostly two-part questions and paraphrases).
- **Text quality:** line-break hyphens, repeated page headers and footers, Wikipedia reference lists, Gutenberg licences, slide titles that repeat.
- **Answer test** on the long set (about 2 Gemini calls per question) not run yet.

### 10.6 Cleaner text (21 December, second part)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| PDF words split at a line end stayed split ("computa-tions"), about 500 different ones in five PDFs | `join_lines()` kept every line-end hyphen; some are real ("wind-tunnel"), so removing all would be wrong | Printed every keep/join decision for the five PDFs and read them; corrected two mistakes in the rule ("mean-squared" was joined, "CON-FIGURATION" was not) | `repair_hyphens()`: the document's own spelling decides, then the model's vocabulary. Text correct; search score NOT better (54 → 53 of 70, MRR 0.660 → 0.657); short set unchanged. Kept for the reader and for Gemini |
| My first "before" measurement for this fix was invalid | The copy of the old index was rebuilt with the new loader when the test opened it | The log listed the PDFs as "new", and both results were identical | Compared with the saved result file of the last commit instead, question by question |
| Page headers, "Page 7" and arXiv stamps were in the middle of sentences | The loader read each page alone, so it could not know which lines repeat | Counted the repeated lines at the page edges of all PDFs; listed every line that the new rule removes | `drop_page_furniture()` (repeated edge lines, and numbers that count with the pages) and `without_sideways()`. PDF questions 53 → **57 of 70**, MRR 0.657 → 0.690; short set unchanged |
| A check of six PDFs in parallel stopped with "CUDA out of memory" | Each process loaded its own embedding model on the 8 GB graphics card | Read the error; the check itself does not need the card | Ran the check on the CPU (`CUDA_VISIBLE_DEVICES=""`). Lesson: at most two or three model processes at once |
| Wikipedia source lists and link boxes were 38–44% of the HTML text | The loader removed noise by tag (`<nav>`, `<footer>`); Wikipedia marks it by class | Measured the share of the text for each class; checked that every answer phrase is still there after the removal | `HTML_NOISE_MARKS` (roles and classes). File mode 27 → **28 of 28**; all files 26 of 28, unchanged (two gained, two lost by moved chunk borders). Questions about a web page's sources cannot be answered any more |
| A scratch script could not import `html.entities` | I had named another scratch script `html.py`, and it hid Python's own `html` module | Read the traceback: the import went to my file | Renamed it. Lesson: never name a script like a standard module |
| **Result of the text cleanup** | | The full long test, before and after | File mode 81% → **84%**, all files 78% → **80%**, short set 98% unchanged. Still open: Gutenberg licence, repeated slide titles, 30 misses |

### 10.7 The right table (21 December, third part)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| Questions about all planets were answered from a small summary sheet (ex06, ex11, ex12) | The schema did not show how big a table is, or that it is a part of another one | Asked each question 3 times per version. Tried prompt rules first: each wording repaired one question and broke another | `find_parts()` proves by the names which table is `ONLY A PART`; the schema shows row counts, file kind and value ranges; Gemini writes a `plan` before the SQL. Long set 33 → **38 of 40**, short set 13/13; the five hard questions through the router 3 → **13 of 15** |
| "How many transit planets in 2026?" got no SQL (xs10) | Gemini could not see that the sheet has a row for 2026, and it had to write `can_answer` first, before any thought | Compared the schema with and without value ranges | Value ranges and the `plan` field: 3 of 3 |
| xs09 was marked wrong for a right answer | My key expected "not found", but the CSV file in the same test has the value | Looked up the value in the file | Key corrected; all earlier runs graded again (26 → 25, 34 → 33) |
| Still open | | | ex16 (one star, two names); xs08 with `/table`; ex06 and ex11 are wrong about 1 time in 3 through the router |

### 10.8 The answer test on long documents (started 21 December, not finished)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| The test stopped after 27 of 60 questions | The free daily limit of Gemini was used up (the table tests of the same day had used a large part) | The test saves after every question and knows the daily limit from the per-minute limit | Nothing is lost: the same command goes on. A failed call is never counted as a wrong answer |
| 4 of 27 answers are "I couldn't find the answer", 1 is partial | In all 5 the evidence was not in the 4 chunks that Gemini got. With the evidence, 17 of 17 are correct | Searched the 5 questions again with 60 results and no limits | NOT fixed yet: ct14 needs more candidates for the reranker; wf11 needs the table's title in its chunks; d319 needs a shorter rewritten question; wf02 and d302 name things that their chunks do not say |

### 10.9 Search fixes after the answer test (21 December)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| The right chunk never reached the reranker (ct14) | 20 candidates were chosen for an index of 77 chunks; now there are 9,771 | Measured 20, 30, 40 and 60 on the long and the short set | 30 candidates. All files 146 → **150 of 182**, file mode 152 → 153, short set unchanged; one question lost (os14) |
| The measurement stopped with "No space left on device" | Three model processes at once; probably Windows made its page file on C: larger (4% of the drive was free) | Checked the free space again after the stop: 7.6 GB | At most two model processes at once; deleted my old index copies |
| Numbers in Word tables were not found (wf11, wf12, wf14) | Each row is its own chunk, and the table's title was in another chunk: "Median (electrons): 5.34" does not say of what | Printed what stands before and after all 16 Word tables; checked PowerPoint too (no problem: the slide title is in the same text) | Each row starts with the table's caption, or the section heading. 3 questions gained, none lost; the detector report 10 → **13 of 14** |
| **Result of both fixes** | | The full long test and the short test | File mode 84% → **86%** (156 of 182), all files 80% → **84%** (153), short set 98% unchanged. Still open: d319, wf02, d302 |

### 10.10 The full answer test on long documents (23 December)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| The first run mixed two versions of the search | It stopped at 27 of 60, and the search was changed after that | Asked all 60 again under a new name, not only the missing 33 | **54 of 60 correct**, 1 partial, 5 wrong (91%). ct14 and wf11 are repaired by the two search fixes |
| 2 of 6 follow-up questions fail (d319, xe20) | The rewrite keeps too many old words (d319), or changes nothing, because the memory does not know which slide the answer came from (xe20) | Compared the rewritten question with the typed one | NOT fixed yet |
| wf02 gives a true sentence that does not answer the question ("a Flight detector") | The right chunk does not name the detector; another chunk has "Classification: Flight" | Compared the answer with the first run (it refused then) | NOT fixed yet |
| sw08 and d302 are not found | Everyday words against technical words; "this work" names no topic | Searched with 80 results and no limits: sw08 is at rank 43, d302 has a score of −8.6 | NOT fixed yet |
| Two grades of the judge are doubtful (os10 too strict, aw14 too kind) | The judge is an LLM too | Read all 60 answers | The grades stay as they are; the notes name the two |

### 10.11 Follow-up questions (23 December)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| "What other problems are on that slide?" was not completed (xe20) | The memory kept questions and answers, but not where an answer came from | Searched with the slide's title in the question: the right slide is at rank 1 | Each turn keeps the cited places (file, slide or section, title). 23 → **24 of 26** long follow-ups found; short conversations 13 of 13 |
| The first new rules broke aw19 ("which one comes first in that list?") | "that list" was treated as a place, so the rewrite named the file and not the list | Compared all 26 rewrites, old and new | The rule says that a list, a number or a study is not a place |
| My explanation of d319 was wrong | I had blamed the long rewrite without a test | Searched with 5 other wordings: none finds the title page | See the next fix: the title page itself is hard to find |
| "Who wrote the note?" (d319) and "Which laboratory did the tests?" (wf20) were not found | The answer is on the title page, which has almost no sentences to match | Listed the first chunks of all long documents: title, authors and date are there | The opening (at least 300 tokens) is saved when a file is indexed, and is an extra source when ONE document is asked about. Both correct now; **26 of 26** out-of-scope questions still refused; search scores unchanged |
| The first version missed the author line of the scanned report | OCR noise filled the 300 tokens, and the next chunk was left out | Printed the token total after each chunk | The opening ends after the chunk that crosses the limit |

### 10.12 Streaming in the web page (23 December)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| A long answer showed only "Thinking…" until it was complete | `/ask` returns one JSON object at the end | Compared Server-Sent Events and lines of JSON | New `POST /ask/stream` (one JSON object per line); a 5,400-character summary now appears in about 45 steps |
| Stop did not stop the server; the next question had to wait | Only the page stopped listening | A fake slow Gemini counts how many pieces it still writes after Stop | The server checks at each piece: it stopped after 3 of 12, and the lock is free |
| The first test failed: `'AnswerSender' object has no attribute 'started'` | The parent class calls `begin()` in its constructor, and the new `begin()` reads `started` | Offline test, before the browser | `started = False` is set first |
| A finished formula could be cut again at its last `$` | My rule looked only for "a `$` with no `$` after it" | Read the function again, then wrote 17 cases | The rule looks only at the text after the last complete formula; 17 of 17 |
| At the end the page jumped below all 25 sources | It always scrolled to the bottom | Live test in the browser | The last lines of the answer stay on the screen; nothing moves if the user scrolled up |
| "Explain the attention mechanism ... with its formula" was not found (seen in this test) | A search miss: section 3.2.1 is at rank 12, and only 4 chunks go to Gemini | Searched with 20 and with 30 candidates: the same rank, so it is not a new fault | NOT fixed yet |

### 10.13 Fewer Gemini calls (24 December)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| "Hi" and "thanks" used up to 3 Gemini calls, and the reply was "I couldn't find the answer" | Every message went through the full pipeline | A list of phrases; the whole message must match. Checked against all 511 test questions | `rag/small_talk.py`: fixed replies, 0 calls; 53 of 53 cases right, no real question taken for small talk |
| The same question in a chat cost 2 or 3 calls each time | No answer was kept | A cache for each chat, tested with a fake Gemini that counts its calls | `rag/session_cache.py`: 60 minutes, 50 answers; second time 0 calls and 0.02 s (first time 7.8 s); 21 of 21 checks |
| The same words can mean something else later ("How many does it have?") | "it" depends on the messages before | Look up at once only if no word points back; else complete the question first | "it" = Mars and then "it" = Venus give two different answers; a repeat costs 1 call |
| "What is the largest planet and how big is it?" was never found again | My first version looked again only if the completion step had changed the question | Read the code again before the test | It looks again after every completion that worked |
| A chat that starts with "hi" was named "Hi" | The name comes from the first message | Seen in the live test | The name comes from the first real question |

### 10.14 Gemma 4 as a last fallback (24 December)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| When both Gemini models reach their daily limit, the user gets passages and no answer | Free limits: 500 and 20 requests per day | Tested Gemma 4 26B (14,400 per day): routing 44 of 50, follow-ups 12 of 13, 1 of 14 hidden instructions worked | **Not added.** The answers were acceptable, but the server was not reliable. The app still shows the best passages |
| The long test stopped after 1 of 60 questions | 503 and 504 errors from the Gemma server | Longer waits (15 to 180 s) and automatic restarts; then a very small request, to see if our question was the cause | 31 of 31 attempts failed in about 75 minutes, and the small request failed 4 of 4: the server was the cause. Test stopped |

### 10.15 The 60-question answer test, repeated (24 December)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| Two follow-up questions had no answer (d319, xe20) | The memory did not know the place of the last answer; the title page was hard to find | Asked all 60 questions again after the two fixes of 10.11 | Both right. Judge: 54 → **56 of 60**; follow-ups 4 → 6 of 6 |
| aw14 was marked wrong, but its answer agrees with the key | The judge connected the note with Chapter I | Read the text of the book: the note is directly under "Chapter II" | The grade in the file stays; the notes give both numbers (judge 56, after reading 57) |

### 10.16 Three display faults (24 and 25 December)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| "Compare ... in a table" showed raw `\|` signs | The page knew paragraphs and lists, but no tables | Seen while recording the demo for the README | A real table from safe elements; a half-written row waits. 14 of 14 page checks, 0 raw signs in a live answer |
| File names showed backticks | Gemini writes `file.pdf` as Markdown code | Same recording | Small code text; Read aloud skips the signs |
| "The average mass is 1320.8333333333333 kg" | SQLite gives all digits, and Gemini copies them | Listed the test questions with long decimals and asked them again | Calculated numbers are rounded (1320.83), file values stay exact; 6 of 6 right |
| My first cell rule could read `\| $5 \| $6 \|` as a formula | It tried to protect a `\|` inside `$...$` | Read the rule again before the test | Split at every `\|` except `\\\|`, as Markdown does |

## Part 11. Phase 8: ready for real use (from 25 December)

### 11.1 One file for all settings (25 December)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| `RAG_EMBED_MODEL` in `.env` did nothing | `generator.py` loaded `.env` after `embeddings.py` had read its model | Listed who reads which setting, saw the order, then proved it with a test: `.env` said bge-small, the app used MiniLM | `rag/config.py` loads `.env`, and every module imports it first. The model of `.env` is used |
| A wrong value was accepted: `RAG_ROUTING=offf` meant "on" | The code only asked "is it not off?" | Same list | Each setting has allowed values; the server does not start and names every mistake |
| An empty `GEMINI_MODEL=` gave an empty model name | `os.getenv(name, default)` uses the default only if the name is missing, not if it is empty | Same list | Empty means the default |
| A wrong limit gave a long traceback, not the clear message | `session_cache.py` reads its limit while it loads, before the check ran | Thought about the order after the first test | The check is now the first line of the server and the terminal app |
| My script that connected the modules broke `reranker.py` and `table_qa.py` | One file had only one import; the other had `import os` inside a function | The script stopped, and the compile check found the second one | Restored the files, corrected the script and the indent; all modules import |

### 11.2 The log and error handling (25 December)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| A question could wait almost 5 minutes when Gemini did not answer, and block all others | 30 s for each try, but 3 tries, for each of up to 3 calls; the library retried by itself, unseen | Read the retry code, then counted the time with a fake clock: 288 s | All retries are in `with_retries()`; one question loses at most about 60 s: 62 s in the same test |
| Error texts were printed in full | `print(e)`; such a text can quote the question or the document | Put the word SECRET in every input and searched the log for it | Type, code and place only; 0 finds |
| A fault in our code looked like a busy server | Every unknown error gives "The server is busy" | Raised a KeyError in the test | The user still gets the plain message, but the log says ERROR and the place |
| A damaged upload stayed in `data/`, in no list, and replaced the good version | The file was saved before it was read | The log showed the same `file_failed` line at each later sync | Taken away again; the old version comes back |
| The memory step failed silently | `except Exception:` with no message | Listed every `except` | `memory_failed` in the log |
| My first `where` always showed the retry code | It took the last 3 places of the error, and those are the wrapper | Read the first test log | Wrapper functions are left out: `router.py:148 choose_route` |

### 11.3 Automatic tests (25 December)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| The upload name `a:b.txt` was refused on Linux, but became `b.txt` on Windows | Python's `Path` reads `a:` as a drive on Windows only | A new test failed | The name is cut at the last `/` or `\` by our own code: refused on both systems |
| The test for an endless SQL query did not see a longer time limit | It checked that the query stops, but not when | Put 12 faults in a copy; the tests caught 11 | The test measures the time too: 12 of 12 |
| My first search test said 52 of 52 questions fail | It gave the scorer the search results, not their place names | Read the failure: all wrong is a fault in the test, not in the search | Correct input: 51 of 52, as in the evaluation |

### 11.4 Separate users, part 1: spaces and guests (25 December)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| User A could get the "memory failed" warning of user B | `memory.last_failed` was one variable for the whole server | Listed every shared variable before the change | Kept for each thread (`threading.local`) |
| The models are not safe for two questions at the same time | Before, the one server lock protected them too; now each user has a lock | Same list | A small lock for the embedding model, the reranker and the OCR. 20 questions of 4 users at once: no mix |
| The clean-up could delete a guest who arrived at that moment | It read the list of users first, and the folders after that | Read the code again with "what if both happen now?" | Folders first, then users |
| With `RAG_REWRITE=on`, questions of all users would be in one cache file | The cache was made for one user | Same list of shared things | The server does not start with both settings on, and says why |
| A test waited forever, and did not fail | It held the lock and waited for a thread that waited for the lock | Planted the fault "one lock for everybody" | The lock is given back first; the test now fails after 20 s, as it must |
| A light grey line at the left edge on phones | The closed menu kept its shadow | Seen on earlier screenshots | The shadow is there only when the menu is open |

### 11.5 Separate users, part 2: chats in a database (25 December)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| Every question failed | I had removed `import uuid` from `api.py` in part 1, and part 2 needs it | The tests failed at once; the database code alone worked, so the fault was in `api.py` | The import is back |
| The page would wait for ever if the database fails | The stream thread ended without a last event | The old tests did not end, they hung | Every error now sends an "error" event; new test with a broken database |
| The answer of an old try could overwrite "Ask again" | Both tries write to the same line | Thought about Stop and "Ask again" at once | Each try has a number, and only the newest can save |
| Deleted text stays in the database file | SQLite only marks the space as free | Searched the file for a deleted question in a test | `PRAGMA secure_delete = ON`; the text is not in the file |
| A saved theme was not used after a reload (from part 1) | The page applied the settings before it knew the user | A screenshot was dark, but "light" was saved | The settings are applied again when the user is known |

### 11.6 Separate users, part 3: sign in with Google (25 December)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| The one-time code of Google would be printed on the screen of the server | uvicorn prints every address, and the code is in the address | Read how the server starts, before the first sign-in | `access_log=False`; our own log never has it |
| `localhost` and `127.0.0.1` would break the sign-in | The same computer, but two sites for cookies: the `state` cookie would be missing | Thought about what the user types | The app first goes to the address that Google knows |
| Behind a proxy, the cookie would not be `Secure` | The proxy takes the https away, so the app sees http | Read my code of part 1 again for the deployment | `RAG_PUBLIC_URL` counts too |
| A test did not see the fault "a login works twice" | The fake Google also refuses a used code, and that hid our fault | Planted 8 faults: 7 caught | The test also checks our side alone: 8 of 8 |

### 11.7 Limits and safety (25 December)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| One visitor could use all free Gemini calls of the day | No limits | Listed everything that a visitor can use up | Limits for each user, for each address and for all together (`rag/limits.py`) |
| A request of 50 GB could fill the disk, with a size check in place | FastAPI saves the upload before our function runs | Read the order in which a request is handled | `Content-Length` is checked first; a request without it is refused |
| "Delete my account" would give new questions | The counter belonged to the user id | Thought like an attacker | It belongs to a hash of Google's number |
| The tests stopped with `MemoryError` | Each reader process loaded the search model (about 1 GB), only for its word list | Looked at what the reader really imports | The server sends the word list; the reader starts in about 1 s |
| A long document would block the questions of everybody | The search model was locked for all parts together | Read the lock of part 8.4 again | Free after each 128 parts |
| `reader.py` read the environment directly | Only `config.py` may do that | The settings test failed | `config.without_secrets()` |

### 11.8 Monitoring (27 December)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| A question stopped by a limit was not in the log | A stream answers with status 200, and the refusal is inside the stream | Compared `/ask` with `/ask/stream` | One function `limit_error` writes the event for both |
| An unchecked email address could become the admin | The app took the address from the token without looking at `email_verified` | Thought about how the admin is found | Only an address that Google has checked is used |
| The status page gave 404 in the demo | First an old demo server still ran the old code; then the fake Google of the demo did not send `email_verified` | Asked `/health` and `/me` what the server knows | Restarted the demo and added the field; the check itself was correct |
| `ANSWERED` in `rag/monitor.py` was never used | Left from the first draft | Read the module again | Removed |
| All tests passed here, and one failed on GitHub | `stats()` keeps its result for 20 s, so a test saw the numbers of the test before it. Here the files ran in two processes, on GitHub in one | Ran the two files together and got the same error | Every test starts with an empty monitor (`tests/conftest.py`); before a commit I run the same commands as GitHub |

### 11.9 Another ticked file gave the old answer (27 December, found by the user)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| In one chat: tick `missions.json`, ask "What is this file about?", tick another file, ask again: the answer was about `missions.json` each time | The memory did not know the ticks. It took "this file" for the file of the last answer and wrote "What is missions.json about?" | Read the log (3 calls, so not the kept answers), then repeated it with the sample files and the real Gemini | The memory gets the names of the ticked files (`CHOSEN_INSTRUCTION` in `rag/memory.py`) |
| The tick was then ignored | A file name in the question was stronger than the tick, also when the app had written that name | Followed one question from the page to the search | `files_to_search`: a typed name, then the ticks, then a name from the conversation |
| The rewriter can still make a mistake | It is an AI | Asked "what if it names another file?" | If it names a file that is not ticked and not typed, the app uses the user's own words |
| "What is the document about?" could get a kept answer about an earlier file | "the document" was not in the list of words that point back | Looked for the same fault in the kept answers | "the document / file / paper ..." are completed first |
| My first correction lost the second file of "How does sun.html compare with it?" | A typed name was used alone | Read the change again before the commit | Both names are used; a test checks it |
| The tests did not find this fault | No test changed the tick inside one chat | | 7 new tests; 6 planted faults, 6 caught |

### 11.10 Gemini stopped in the middle of an answer (27 December, found in the log)

| Problem | Cause | Approach | Fix and result |
|---|---|---|---|
| Two questions ended with "The server is busy", without all the tries | Gemini broke off after the first words, and only the start of a stream was tried again | The log had an error but no `gemini_retry` line before it | The app takes the half answer back and makes this one call again, once (`generate_text`) |
| The user had to ask again, and that costs 3 calls and one more question of the day | The whole question started from zero | Counted the calls in the log | Only the last call is repeated: 1 call |
| A new test passed only together with other tests | It read the log, which only the server tests start | Ran the test alone | The check is now in the server test |
