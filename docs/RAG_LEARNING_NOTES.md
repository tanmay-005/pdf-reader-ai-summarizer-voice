# RAG Project: Learning Notes (context for Claude chat)

> **For Claude (chat):** I'm Tanmay, learning Generative AI by building a RAG (Retrieval-Augmented Generation) app step by step, with Claude Code writing the code alongside me. This document is my full project context: what we built, why, how each part works, what went wrong and what I learned. The complete current source code is in the **Appendix** at the end. Please use this to answer my questions, explain concepts simply with concrete examples, and quiz me if I ask. Assume I'm a beginner-to-intermediate Python learner.

**Repo:** https://github.com/tanmay-005/pdf-reader-ai-summarizer-voice
**Last updated:** 2026-12-11. Basic RAG pipeline complete (Steps 1–5). Paused before Phase 1.1.

---

## Contents
1. Project background and goal
2. Setup and tech stack
3. How RAG works (the big picture)
4. Step 1: Loading data
5. Step 2: Chunking
6. Step 3: Embeddings and the vector store
7. Step 4: Retrieval
8. Step 5: Generation with Gemini
9. Problems we hit and how we fixed them
10. Concept questions I asked
11. How to run everything
12. Commit history
13. Roadmap (what's next)
14. Appendix: full source code

---

## 1. Project background and goal

The project started as a **Tkinter desktop app**: upload a PDF, extract its text with `pdfplumber`, summarize it with the `facebook/bart-large-cnn` model (using my own `chunk_text()` with map-reduce summarization), and read it aloud with `edge-tts`. Those older files (`main.py`, `pdf_utils.py`, `summarizer.py`, `tts_utils.py`, `gui.py`) are still in the repo, untouched.

**Change of plan (2026-12-03):** turn it into a **Gen AI project with RAG and an LLM**.
- **Goal:** give the app **any type of document** (structured or unstructured) and ask questions about it. The sample files in `data/` (solar system facts) are **test data only**.
- **Method:** first build the most basic RAG pipeline from scratch (no LangChain) so I understand every piece. Then improve each piece step by step toward a deployable, production-ready app. I learn each step as we build it.

---

## 2. Setup and tech stack

| Thing | Value |
|---|---|
| OS | Windows 11, PowerShell |
| Python | 3.11.5 in `.venv` (the system Python is 3.14, but the project uses the venv) |
| GPU | CUDA, PyTorch `2.14.0+cu126` |
| PDF reading | `pdfplumber` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` via `sentence-transformers` **3.4.1** |
| `transformers` | pinned at **4.44.2** (the old summarizer relies on it) |
| Vector store | our own, built with **numpy** (saved to `vector_db/`) |
| LLM | **Google Gemini** via the `google-genai` SDK (3.9.0), default model `gemini-3.8-flash`, free tier |
| API key | stored in `.env` (gitignored), read with `python-dotenv`. `.env.example` is the committed template. |

**Project layout (RAG part):**
```
data/                  sample documents (test data)
  solar_system.txt     3 paragraphs of facts (unstructured)
  planets.csv          5 planets: name, type, moons, distance (structured)
  missions.json        3 space missions (structured, with a nested list)
rag/
  loaders.py           Step 1: files -> Documents
  chunking.py          Step 2: Documents -> chunks
  embeddings.py        Step 3a: text -> vectors
  vector_store.py      Step 3b: store vectors + texts + metadata, save/load
  retriever.py         Step 4: question -> top-k chunks
  generator.py         Step 5: chunks + question -> answer (Gemini)
  pipeline.py          ties it all together: interactive Q&A app
vector_db/             generated index (gitignored, rebuilt automatically)
.env                   my API key (gitignored, never committed)
.env.example           template for .env
```

---

## 3. How RAG works (the big picture)

RAG = **R**etrieval-**A**ugmented **G**eneration. An LLM has never seen my documents, and when it doesn't know something it may confidently make it up (**hallucination**). RAG fixes this by finding the relevant pieces of my documents and putting them in front of the LLM with the question.

**Analogy: an open-book exam.** Without RAG, the LLM answers from memory. With RAG, we hand it the right pages of the textbook and the rule is "only use what's on these pages."

Two halves:
```
INDEXING (done once, saved to disk)          QUERYING (every question)
Step 1  load files   -> Documents            Step 4  embed question -> find closest chunks
Step 2  chunk        -> small pieces         Step 5  chunks + question -> LLM -> cited answer
Step 3  embed + store -> vectors on disk
```

---

## 4. Step 1: Loading data (`rag/loaders.py`)

**Job:** turn any file into the same simple shape, a `Document`, so later steps never care about file types.

### The `Document` class
```python
@dataclass
class Document:
    text: str                                    # the content (searched, read by the LLM)
    metadata: dict = field(default_factory=dict) # facts ABOUT the text: source, page, row...
```
- Think of an index card: front = `text`, back = `metadata`.
- Metadata is never embedded. It's kept so the final answer can cite its source ("planets.csv, row 4").
- `@dataclass` auto-writes `__init__`. `field(default_factory=dict)` gives each Document its own new empty dict (writing `= {}` would make every Document share one dict, which is a classic Python bug).

### Unstructured data (no fixed schema)
- **`load_pdf(path)`**: one Document **per page**, with `"page": n` in metadata. Uses `enumerate(pdf.pages, start=1)` so pages count from 1. Skips blank or image-only pages (`if text and text.strip()`). Improvement over the old `pdf_utils.py`, which glued all pages together and lost page numbers.
- **`load_text(path)`**: whole `.txt`/`.md` file = one Document. Read with `encoding="utf-8"`. Returns a **list** (like every loader) so all loaders behave the same.

### Structured data (rows and fields)
Key idea: **embedding models and LLMs understand sentences, not tables.** A raw CSV line like `Mars,terrestrial,2,227.9` means nothing alone, so each row becomes readable `key: value` text.
- **`record_to_text(record)`**: `{"name": "Mars", "moons": "2"}` → `"name: Mars\nmoons: 2"`.
- **`load_csv(path)`**: `csv.DictReader` reads the header row and returns each row as a dict. One Document **per row**, metadata `"row": n`.
- **`load_json(path)`**: handles a list of objects or a single object (wraps it in a list). Nested values (lists/dicts) are turned into JSON strings with `json.dumps` so they fit on one line, e.g. `targets: ["Jupiter", "Saturn"]`. One Document per record, metadata `"record": n`.

### The dispatcher
```python
LOADERS = {".pdf": load_pdf, ".txt": load_text, ".md": load_text, ".csv": load_csv, ".json": load_json}
```
- Maps file extension → function (functions stored as values, no `()`).
- `load_file(path)` looks up the extension (lowercased) and calls the right loader, or raises a clear `ValueError` for unsupported types.
- `load_directory(folder)` uses `rglob("*")` to find every file in the folder and sub-folders, skips unsupported ones, and uses **`extend`** (not `append`) so the result is one flat list.
- Adding a new file type = write one function + add one line to `LOADERS`.

**Result on sample data:** 9 Documents (3 JSON records + 5 CSV rows + 1 text file).

**Ideas to remember:** one common format; metadata is for citations; structured data gets turned into sentences.

---

## 5. Step 2: Chunking (`rag/chunking.py`)

**Job:** cut big Documents into small, similar-sized pieces ("chunks").

**Why:**
1. **Precision.** One embedding of an 800-word page covering five topics is "blurry". One embedding of a 40-word piece on one topic is "sharp". One chunk ≈ one idea.
2. **The LLM's context window is limited**, so we send it a few small, relevant pieces, not whole books.

**Two rules:** never cut mid-sentence; let neighbouring chunks **overlap** a little.

### Functions
- **`split_into_sentences(text)`**: regex `(?<=[.!?])\s+` splits on whitespace that comes right after `.`, `!` or `?`. The `(?<=...)` look-behind checks the punctuation without removing it, so it stays on the sentence. `"Hi there. How are you? Fine!"` → `["Hi there.", "How are you?", "Fine!"]`. Better than my old `text.split(". ")`, which missed `?`/`!`/newlines and removed the full stop.
- **`split_long_sentence(sentence, chunk_size)`**: backup for a "sentence" longer than the limit (e.g. a PDF table with no full stops): cut it by words. `("a b c d e f g", 3)` → `["a b c", "d e f", "g"]`.
- **`chunk_text(text, chunk_size=200, overlap=40)`**: the main logic. Think of **packing boxes**: each box (chunk) holds at most `chunk_size` words; items are whole sentences. When the next sentence won't fit, seal the box, start a new one, and first copy the last sentence(s) of the sealed box into it (the overlap). The overlap is collected by walking **backwards** over the sealed chunk, with two stopping rules:
  - **Rule A:** don't carry more than about `overlap` words.
  - **Rule B:** don't carry so much that the new sentence won't fit (this was a bug fix: the first version produced a 41-word chunk with a 40-word limit).
  - At the end, the last partly-filled box is sealed by hand (forgetting this loses the end of every document).
- **`chunk_documents(documents, chunk_size, overlap)`**: chunks every Document. Each chunk is still a `Document`, with metadata `{**parent_metadata, "chunk": i}`. The `**` copies the parent's metadata into a **new** dict (so chunks don't share one dict) and adds the chunk number.

### Worked example (`solar_system.txt`, chunk_size=40, overlap=20)
Sentences: S1 (17 words), S2 (17), S3 (13), S4 (19), S5 (20), S6 (21).
```
Chunk 1: S1 S2
Chunk 2:    S2 S3          <- S2 repeated = overlap
Chunk 3:       S3 S4
Chunk 4:          S4 S5
Chunk 5:                S6 <- no overlap: carrying S5 (20) + S6 (21) = 41 > 40 (Rule B)
```
With the real defaults (200/40) the ~120-word text file fits in a single chunk, so 9 Documents → 9 chunks.

**Choosing sizes:** too small = sharp search but little context and many chunks; too big = blurry search. A common starting point is 150–300 words with 10–20% overlap.

**Ideas to remember:** small chunks give precise search; cut at sentence boundaries; overlap keeps ideas whole across borders; chunks inherit metadata.

---

## 6. Step 3: Embeddings and the vector store

### 6a. `rag/embeddings.py`
An **embedding** is a list of numbers (a vector) that represents what a text **means**. Texts with similar meaning get similar vectors, even with no shared words.

**Analogy: a map.** Every sentence gets a location; similar meanings land close together. A real map has 2 coordinates; our model uses **384**.

- **Model:** `all-MiniLM-L6-v2`: small (~90 MB), fast, runs on the GPU, free, local (data never leaves the PC), 384 numbers per text. It reads at most ~256 tokens (~190 words); anything longer is **silently cut off**, which is why chunks stay around 200 words.
- **`get_model()`**: **lazy loading**: load the model on first use, store it in a global `_model`, reuse it afterwards. Picks `cuda` if available.
- **`embed_texts(texts, batch_size=32)`**: list of strings → numpy array of shape `(len(texts), 384)`; row i = embedding of text i. `batch_size=32` processes 32 texts at once on the GPU. `normalize_embeddings=True` scales every vector to length 1. `float32` halves memory.
- **`embed_query(text)`**: one string → one vector of shape `(384,)`.
- **`cosine_similarity(a, b)`**: the angle between two vector "arrows": ~1 = same meaning, ~0 = unrelated. The full formula is `dot(a,b) / (len(a) × len(b))`, but since vectors are normalized to length 1 it's **just the dot product** (multiply matching numbers, add them up). Example: `[0.6,0.8,0]·[0.8,0.6,0] = 0.48+0.48+0 = 0.96`.
- A warnings filter hides a harmless `transformers` FutureWarning about `clean_up_tokenization_spaces`.

**Real demo:** question "Which planet is the hottest?"
```
0.544  Venus has surface temperatures around 465 degrees Celsius.   <- wins with almost no shared words
0.444  Mars has the largest volcano in the Solar System.            <- same topic, different fact
0.199  Voyager 1 was launched by NASA in 1977.
0.053  I like eating pizza on Fridays.
```
Scores are relative; the **ranking** is what matters.

### 6b. `rag/vector_store.py`
A vector database stores chunks + embeddings and finds the closest ones to a question. We built our own with numpy to see there's no magic; a real one (Chroma/FAISS/Qdrant) comes later.

- **Three lined-up lists:** `vectors` (N × 384 numpy array), `texts` (N strings), `metadata` (N dicts). **Position i in each belongs to the same chunk.** Find the best row in `vectors`, and the same index gives the text and source.
- `np.zeros((0, dim))` = an empty table that already knows it's 384 columns wide.
- **`add_documents(documents)`**: embeds all texts in one call, then `np.vstack` stacks the new rows underneath the existing ones; `extend` keeps texts and metadata in the same order.
- **`save()` / `load()`**: embedding is the slow step, so do it once and save. `vectors.npy` (numpy binary) + `chunks.json` (human-readable texts + metadata). `load` is a `@classmethod`: called as `VectorStore.load()`, it builds and returns a new filled store.
- **`build_index()`**: Step 1 → Step 2 → Step 3 → save. The whole indexing half.

**Result:** `(9, 384)` vectors saved; reloaded data identical.

**Ideas to remember:** embedding = meaning as numbers; similar meaning = nearby vectors; cosine similarity = dot product when normalized; the store = three lined-up lists saved to disk.

---

## 7. Step 4: Retrieval (`rag/retriever.py`)

**Job:** given a question, find the k chunks whose meaning is closest. **Analogy:** a librarian who brings back the 3 most relevant pages plus a note of which book each came from.

- **`SearchResult`**: like a Document plus a `score`.
- **`search(store, question, k=3, min_score=0.0)`**:
  1. `q_vec = embed_query(question)`. The question **must** use the same embedding model as the chunks (same "map"), or the coordinates can't be compared.
  2. `scores = store.vectors @ q_vec`. `@` is **matrix multiplication**: (N × 384) @ (384,) → N scores, i.e. one dot product per chunk, all at once in fast C code. Each score is a cosine similarity.
  3. `top_indices = np.argsort(scores)[::-1][:k]`. `argsort` returns the **positions** that would sort low→high, `[::-1]` reverses to high→low, `[:k]` keeps k. Positions (not values) are needed to look up text and metadata. Example: scores `[0.21,0.08,0.55,0.12,0.70]` → argsort `[1,3,0,2,4]` → reversed `[4,2,0,3,1]` → top 3 `[4,2,0]`.
  4. Build results from the lined-up lists, stopping (`break`) at the first score below `min_score` (sorted best-first, so the rest are lower too).
- **`load_or_build_store()`**: load `vector_db/` if it exists, else build it. **Note:** after adding or changing files in `data/`, delete `vector_db/` so it rebuilds.
- **`format_source(metadata)`**: `{"source": "data\\planets.csv", "row": 4}` → `"planets.csv, row 4"` (uses `page`, `row` or `record`, whichever exists).

### Real results (k=3)
| Question | Top result | Lesson |
|---|---|---|
| Which planet is the hottest? | solar_system.txt (0.697) | Works. The whole file is one chunk at size 200, so extra text rides along (chunk-size trade-off). |
| How many moons does Mars have? | planets.csv row 4 (0.678) | Works because CSV rows became `key: value` text. |
| What did India send to the Moon? | missions.json record 2 (0.487) | **Embeddings at their best:** the record says "ISRO"/"Chandrayaan-3", never "India". Keyword search would miss it. |
| Which planet has the most moons? | Mars 0.574, Venus 0.569, Mercury 0.567 | **Fails.** Jupiter (95 moons) isn't in the top 3. Embeddings capture what text is *about*, not how to *compare values*. All planet rows look equally similar. Fix later: query tables directly (Phase 5). |
| What is the capital of France? | Jupiter row (0.242) | Search **always returns something**, even when nothing is relevant. Scores are much lower (~0.2 vs 0.5–0.7), so `min_score` filters these out. |

**Ideas to remember:** embed the question with the same model; `vectors @ q_vec` scores every chunk at once; `argsort` gives positions; retrieval always returns something (use `min_score`) and can't compare or count values.

---

## 8. Step 5: Generation with Gemini

### `rag/generator.py`
**Job:** give the LLM the question + retrieved chunks; get back an answer based only on those chunks, with citations. This is the **G** in RAG.

- **API key handling:** `load_dotenv()` reads `.env` into environment variables; `os.getenv("GEMINI_API_KEY")` reads the key. The key is **never** in code, because code goes to GitHub and leaked keys get abused fast. `.env` is gitignored; `.env.example` (placeholder only) is committed as a template.
- **`DEFAULT_MODEL = "gemini-3.8-flash"`**: overridable with `GEMINI_MODEL=...` in `.env`. Model names change often; `python -m rag.generator --list-models` lists what my key can use.
- **`SYSTEM_INSTRUCTION`**: the standing rules (weighted more strongly than the prompt):
  - every fact must come from the sources;
  - general knowledge may be used only to **understand** the question and connect it to the sources (e.g. ISRO = India's space agency), never to add facts;
  - cite sources as `[1]`, `[2][3]`;
  - if the sources don't contain the answer, reply exactly *"I couldn't find the answer in the provided documents."* (an approved way to say "I don't know", which prevents hallucination);
  - be concise.
  Writing these rules is **prompt engineering**. Too strict = unhelpful; too loose = hallucination.
- **`get_client()`**: lazy-creates the Gemini client; clear error if the key is missing. Configures **automatic retries** (`HttpRetryOptions`: 5 attempts, starting at 2s and doubling, max 30s) on HTTP 429 (rate limit), 500 and 503 (server busy).
- **`build_prompt(question, results)`**: builds the text Gemini reads:
  ```
  Sources:
  [1] (planets.csv, row 4)
  name: Mars
  type: terrestrial
  moons: 2
  ...

  [2] (planets.csv, row 1)
  ...

  Question: How many moons does Mars have?
  ```
  Numbered sources let Gemini cite `[1]` and let us map `[1]` back to `planets.csv, row 4` (thanks to metadata carried from Step 1). The question goes last. With no results, the prompt says `(no relevant sources were found)`.
- **`generate_answer(question, results, model=None, temperature=0.2)`**: model priority: argument → `GEMINI_MODEL` → default. **Temperature** controls randomness: 0–0.3 = consistent and factual (good for RAG), 0.7–1.0 = creative. `(response.text or "").strip()` guards against an empty response. **This is the only function that knows about Gemini**, so switching to Claude/OpenAI/a local model means changing one function.

### `rag/pipeline.py`
- `TOP_K = 4` chunks to the LLM; `MIN_SCORE = 0.3`.
- **`ask(store, question)`**: `search(...)` then `generate_answer(...)`. The whole querying half in two lines. Returns answer + results so the app can list sources.
- **`main()`**: loads the index once, then a `while True` loop: read a question, `exit`/`quit`/`q` to stop, skip empty input, `try/except` so network errors, a wrong key or rate limits print an error instead of crashing, then print the answer and the sources with scores.

### Real results (my run)
```
You: How many moons does Mars have?
AI: Mars has 2 moons [1].
Sources: [1] planets.csv, row 4 (0.68)  [2] row 1 (0.52)  [3] row 2 (0.51)  [4] row 3 (0.50)

You: What did India send to the Moon?
AI: India sent the Chandrayaan-3 mission to the Moon [1].
Sources: [1] missions.json, record 2 (0.49) ...

You: What is the capital of France?
AI: I couldn't find the answer in the provided documents.      (no chunks passed MIN_SCORE, so no sources)

You: Which planet has the most moons?
AI: Among the listed planets, Mars has the most moons, with 2 moons [1].   <- WRONG (Jupiter has 95)
Sources: Mars 0.57, Venus 0.57, Mercury 0.57, Earth 0.55   <- near-tie; Jupiter was 5th and cut off by TOP_K=4
```
**The key lesson:** a RAG system is only as good as its retrieval. When retrieval misses something, the LLM gives a confident, cited, wrong answer, because it can't know what it wasn't shown. Raising `TOP_K` to 5 would fix this 5-row CSV by luck but fail on a 100-row one; the real fix is querying tables directly. Also: Gemini's wording varies slightly between runs even at temperature 0.2. And the app lists all 4 retrieved sources even though only [1] was cited (improvement for later: show only cited sources).

**Ideas to remember:** RAG = open-book exam; the system instruction sets the rules; numbered sources make citations possible; API keys go in `.env`, never in code.

---

## 9. Problems we hit and how we fixed them

| Problem | Cause | Fix / lesson |
|---|---|---|
| A 41-word chunk with a 40-word limit | Overlap carried before checking the next sentence fits | Added Rule B in `chunk_text`; stress-tested 2,000 random texts |
| Latest `sentence-transformers` would upgrade `transformers` to 5.x | Version conflict with the pinned 4.44.2 | Pinned `sentence-transformers>=3.0,<4` (installed 3.4.1) |
| Harmless warnings on first model download (symlinks, `hf_xet`) | Hugging Face cache on Windows | Ignore; they're about download speed, not correctness |
| `404 NOT_FOUND` for `gemini-flash-latest` | That alias doesn't exist for my key | Listed models with `--list-models`, switched to `gemini-3.8-flash` |
| My real API key ended up in `.env.example` | That file is the committed template, not gitignored | Put the placeholder back; key lives only in `.env`. It was never committed. |
| "What did India send to the Moon?" got "couldn't find" | Rule "no outside knowledge" was too strict to link India ↔ ISRO | Allowed general knowledge for *understanding* the question only |
| `503 UNAVAILABLE: high demand` | Google's servers briefly overloaded | Automatic retries with exponential backoff |
| "Which planet has the most moons?" answered Mars | Retrieval limitation (can't compare values) | Not fixed yet; planned for Phase 5 (table querying) |

---

## 10. Concept questions I asked

**"So overlap is for when the size doesn't match the chunk size?"**
No. Two different jobs:
- **Chunk size** decides *where we cut* (size). Box-packing seals a chunk when the next sentence won't fit; `split_long_sentence` handles a sentence too big on its own.
- **Overlap** makes sure cutting doesn't break meaning (context at borders). Example: chunk 1 ends "...the largest volcano, Olympus Mons." and chunk 2 starts "It is about three times the height of Mount Everest." Asking "How tall is Olympus Mons?": chunk 1 has the name but not the height; chunk 2 has the height but only says "It". With overlap, chunk 2 starts with the Olympus Mons sentence, so it holds both. Analogy: panorama photos, where each photo includes a bit of the previous one.

**"Why is there no overlap between chunk 4 and chunk 5?"**
Rule B. Chunk 4's last sentence (Venus, 20 words) + the next sentence (Mars, 21 words) = 41 > 40. `chunk_size` is a hard limit (the embedding model silently cuts off long text); overlap is a nice-to-have, and sentences can't be split, so the overlap was skipped. It only happens because the demo numbers are tiny; with 200/40 it almost never triggers.

**"The text files are only examples. I want to input any document and question it."**
The code is already generic: loaders pick by file extension, and chunking/embedding/search work on any text. To use my own file: put it in `data/`, delete `vector_db/`, run the pipeline. Still missing for "any document": Word/Excel/PowerPoint/web loaders, OCR for scanned PDFs, an upload button, incremental indexing, and table querying. (Also: on the Gemini free tier, retrieved chunks are sent to Google, so avoid private documents there.)

---

## 11. How to run everything (PowerShell, from the project folder)

```powershell
.\.venv\Scripts\python.exe -m rag.loaders        # Step 1 demo: list loaded Documents
.\.venv\Scripts\python.exe -m rag.chunking       # Step 2 demo: show chunks (size 40, overlap 20)
.\.venv\Scripts\python.exe -m rag.embeddings     # Step 3a demo: similarity scores
.\.venv\Scripts\python.exe -m rag.vector_store   # Step 3b: build and save the index
.\.venv\Scripts\python.exe -m rag.retriever      # Step 4 demo: 5 test questions
.\.venv\Scripts\python.exe -m rag.generator      # Step 5: print the prompt (no API call)
.\.venv\Scripts\python.exe -m rag.generator --list-models   # models my key can use
.\.venv\Scripts\python.exe -m rag.pipeline       # THE APP: ask questions, 'exit' to quit
```
After changing files in `data/`, delete the `vector_db/` folder so the index rebuilds.

---

## 12. Commit history (RAG part)

| Commit | Message |
|---|---|
| `1f48617` | Add document loaders for PDF, TXT, CSV and JSON |
| `1099777` | Split documents into overlapping sentence-based chunks |
| `3ffff70` | Embed chunks and store them in a local vector database |
| `c09cf32` | Retrieve the most relevant chunks for a question |
| `4956326` | Generate cited answers from retrieved chunks with Gemini |

Commit style: verb-first descriptive titles (no "RAG Step N").

---

## 13. Roadmap (what's next)

Order: **Phase 1 → 2 → 4 → 5 → 3 → 6 → 7 → 8.** Next up: **Phase 1.1.**

**Phase 1: Measure before improving.** Without a scorecard, "better" is a guess.
- 1.1 Evaluation set: 15–20 questions with expected answers and sources
- 1.2 Retrieval metrics: hit rate, MRR (did the right chunk make the top k?)
- 1.3 Answer metrics: correctness and faithfulness, graded by an LLM ("LLM-as-a-judge")

**Phase 2: Accept any document.**
- 2.1 Loaders for Word, Excel, PowerPoint, HTML/web pages
- 2.2 Better PDF reading: tables, headings, multi-column layouts
- 2.3 OCR for scanned PDFs and images
- 2.4 Incremental indexing: only embed new or changed files (file hashing)

**Phase 3: Smarter chunking.**
- 3.1 Token-based chunking (count what the model counts)
- 3.2 Structure-aware chunking (split at headings/sections)
- 3.3 Compare chunk sizes using the evaluation

**Phase 4: Better retrieval** (usually the biggest quality gains).
- 4.1 Real vector database (ChromaDB or Qdrant): indexes, approximate nearest-neighbour search
- 4.2 Hybrid search: BM25 keywords + embeddings (exact names, codes, IDs)
- 4.3 Reranking: a cross-encoder re-sorts the top 20 down to the best 4
- 4.4 Query rewriting: the LLM rephrases vague questions before searching
- 4.5 Metadata filtering ("search only in report.pdf")
- 4.6 Try a stronger embedding model and compare

**Phase 5: Structured data** (fixes the Jupiter problem).
- 5.1 The LLM writes pandas/SQL to query CSV/Excel directly (text-to-SQL, tool use)
- 5.2 Routing: decide whether a question needs search or a table query (first agent building block)

**Phase 6: Better answers.**
- 6.1 Show only the sources actually cited
- 6.2 Conversation memory for follow-up questions
- 6.3 Streaming answers word by word
- 6.4 Guardrails, including prompt injection hidden in documents

**Phase 7: A real app.**
- 7.1 Backend API with FastAPI (`/upload`, `/ask`)
- 7.2 Web UI: upload files, chat, see sources
- 7.3 Bring back the original features: summarize a document, read answers aloud (TTS)

**Phase 8: Production-ready.**
- 8.1 Config file · 8.2 Logging and error handling · 8.3 Automated tests (pytest) · 8.4 Docker · 8.5 Cloud deployment · 8.6 Monitoring (latency, cost per question, failures)

Along the way: compare what we built by hand with how LangChain / LlamaIndex do the same things.

---

## 14. Appendix: full source code

The exact current code of every RAG file, plus config files. (`.env` is not included; it holds my private API key.)

### `rag/loaders.py`

```python
"""
STEP 1 of the RAG pipeline: LOADING DATA
=========================================

Goal: turn any file (PDF, TXT, CSV, JSON...) into a list of `Document` objects.

Every later step (chunking, embedding, retrieval) only ever sees `Document`s,
so it never has to care which file type the text came from.

    file  --->  loader  --->  [Document, Document, ...]

A Document has two parts:
  - text:     the actual content the LLM will eventually read
  - metadata: facts ABOUT the text (which file, which page, which row...)
              We never embed metadata, but we keep it so the final answer can
              cite its source: "according to report.pdf, page 4..."
"""

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber


@dataclass
class Document:
    text: str
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# UNSTRUCTURED data: free-flowing text with no fixed schema (PDF, TXT, MD).
# We just need to pull the raw text out.
# ---------------------------------------------------------------------------

def load_pdf(path):
    """One Document PER PAGE, so we remember the page number for citations."""
    docs = []
    with pdfplumber.open(path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text and text.strip():  # skip blank / image-only pages
                docs.append(Document(
                    text=text,
                    metadata={"source": str(path), "type": "pdf", "page": page_number},
                ))
    return docs


def load_text(path):
    """Plain .txt / .md files: the whole file becomes one Document."""
    text = Path(path).read_text(encoding="utf-8")
    return [Document(text=text, metadata={"source": str(path), "type": "text"})]


# ---------------------------------------------------------------------------
# STRUCTURED data: rows & fields with a fixed schema (CSV, JSON).
# Embedding models understand SENTENCES, not spreadsheets, so we convert each
# record into readable "key: value" text. One record = one Document, because
# a single row is usually the unit someone asks a question about.
# ---------------------------------------------------------------------------

def record_to_text(record):
    """{'name': 'Asha', 'city': 'Pune'}  ->  'name: Asha\ncity: Pune'"""
    return "\n".join(f"{key}: {value}" for key, value in record.items())


def load_csv(path):
    docs = []
    with open(path, newline="", encoding="utf-8") as f:
        for row_number, row in enumerate(csv.DictReader(f), start=1):
            docs.append(Document(
                text=record_to_text(row),
                metadata={"source": str(path), "type": "csv", "row": row_number},
            ))
    return docs


def load_json(path):
    """Supports a list of objects  [{...}, {...}]  or a single object  {...}."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    records = data if isinstance(data, list) else [data]

    docs = []
    for index, record in enumerate(records, start=1):
        # Nested values (lists/dicts) are kept as compact JSON strings for now.
        flat = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                for k, v in record.items()}
        docs.append(Document(
            text=record_to_text(flat),
            metadata={"source": str(path), "type": "json", "record": index},
        ))
    return docs


# ---------------------------------------------------------------------------
# Dispatcher: pick the right loader from the file extension.
# Adding a new file type later = write one function + add one line here.
# ---------------------------------------------------------------------------

LOADERS = {
    ".pdf": load_pdf,
    ".txt": load_text,
    ".md": load_text,
    ".csv": load_csv,
    ".json": load_json,
}


def load_file(path):
    loader = LOADERS.get(Path(path).suffix.lower())
    if loader is None:
        raise ValueError(f"Unsupported file type: {path}")
    return loader(path)


def load_directory(folder):
    """Load every supported file in a folder (and its sub-folders)."""
    docs = []
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() in LOADERS:
            docs.extend(load_file(path))
    return docs


if __name__ == "__main__":
    # Try it:  python -m rag.loaders
    documents = load_directory("data")
    print(f"Loaded {len(documents)} documents\n")
    for doc in documents:
        print(doc.metadata)
        print(doc.text[:150].replace("\n", " | "), "\n")
```

### `rag/chunking.py`

```python
"""
STEP 2 of the RAG pipeline: CHUNKING
====================================

Goal: cut big Documents into small, similar-sized pieces ("chunks").

    [Document, Document, ...]  --->  chunker  --->  [Document, Document, Document, ...]
         (uneven sizes)                                 (each <= chunk_size words)

Why?
  - Search is more precise on small pieces: one chunk = one idea, so the
    chunk that matches a question isn't diluted by unrelated text.
  - The LLM has a limited context window, so we can only send it a few
    small chunks, not whole books.

Two rules we follow:
  1. Never cut in the middle of a sentence (a half-sentence loses its meaning).
  2. Let neighbouring chunks OVERLAP a little, so an idea that sits on the
     border between two chunks still appears whole in at least one of them.

A chunk is still a `Document`: same text + metadata shape as Step 1, so every
later step keeps working with one simple type.
"""

import re

from rag.loaders import Document, load_directory


def split_into_sentences(text):
    """
    "Hi there. How are you? Fine!"  ->  ["Hi there.", "How are you?", "Fine!"]

    The regex splits on whitespace that comes right AFTER . ! or ?
    (?<=[.!?]) is a "look-behind": it checks the previous character without
    removing it, so the punctuation stays attached to its sentence.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s for s in sentences if s]  # drop empty strings


def split_long_sentence(sentence, chunk_size):
    """Rare case: a single 'sentence' longer than chunk_size (e.g. a PDF table
    with no full stops). We have no choice but to cut it by words."""
    words = sentence.split()
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]


def chunk_text(text, chunk_size=200, overlap=40):
    """
    Pack whole sentences into chunks of at most `chunk_size` words.
    Each new chunk starts with the last ~`overlap` words of the previous one.
    """
    # 1. Break text into sentences, splitting any oversized ones by words.
    sentences = []
    for sentence in split_into_sentences(text):
        if len(sentence.split()) > chunk_size:
            sentences.extend(split_long_sentence(sentence, chunk_size))
        else:
            sentences.append(sentence)

    chunks = []
    current = []        # sentences in the chunk we are currently filling
    current_words = 0   # how many words are in `current`

    for sentence in sentences:
        n_words = len(sentence.split())

        # 2. If this sentence would overflow the chunk, close the chunk...
        if current and current_words + n_words > chunk_size:
            chunks.append(" ".join(current))

            # 3. ...and start the next one with the overlap: walk backwards
            #    over the closed chunk, keeping sentences until we have
            #    roughly `overlap` words. We also stop if the carried text
            #    would leave no room for the new sentence (the chunk would
            #    go over chunk_size).
            carried, carried_words = [], 0
            for prev in reversed(current):
                prev_words = len(prev.split())
                if carried_words + prev_words > overlap:
                    break
                if carried_words + prev_words + n_words > chunk_size:
                    break
                carried.insert(0, prev)
                carried_words += prev_words
            current, current_words = carried, carried_words

        # 4. Add the sentence to the chunk being filled.
        current.append(sentence)
        current_words += n_words

    # 5. Don't forget the last, partly-filled chunk.
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_documents(documents, chunk_size=200, overlap=40):
    """
    Chunk every Document. Each chunk inherits its parent's metadata and gets
    a `chunk` number, so we can still cite "report.pdf, page 4, chunk 2".

    Small Documents (like one CSV row) fit in a single chunk and pass through
    unchanged apart from getting chunk = 1.
    """
    chunked = []
    for doc in documents:
        for i, piece in enumerate(chunk_text(doc.text, chunk_size, overlap), start=1):
            chunked.append(Document(
                text=piece,
                metadata={**doc.metadata, "chunk": i},  # copy parent metadata + add chunk no.
            ))
    return chunked


if __name__ == "__main__":
    # Try it:  python -m rag.chunking
    documents = load_directory("data")

    # Tiny numbers so you can SEE the splitting and overlap on our small sample.
    # Real projects use bigger values (we default to 200 / 40).
    chunks = chunk_documents(documents, chunk_size=40, overlap=20)

    print(f"{len(documents)} documents  ->  {len(chunks)} chunks\n")
    for c in chunks:
        if c.metadata["type"] == "text":  # show only the text file's chunks
            print(c.metadata, f"({len(c.text.split())} words)")
            print(c.text, "\n")
```

### `rag/embeddings.py`

```python
"""
STEP 3a of the RAG pipeline: EMBEDDINGS
=======================================

Goal: turn text into a list of numbers (a "vector") that captures its MEANING.

    "Mars has a huge volcano"   --->  embedding model  --->  [0.02, -0.11, 0.07, ... 384 numbers]

The magic property: texts with SIMILAR MEANING get SIMILAR NUMBERS, even if
they share no words.

    "Which planet is the hottest?"   ┐  vectors point in almost
    "Venus has the highest temps."   ┘  the same direction  -> similar

    "Which planet is the hottest?"   ┐  vectors point in
    "Voyager 1 launched in 1977."    ┘  different directions -> not similar

This is what lets RAG find the right chunk for a question by meaning,
not just by matching keywords.

Model: all-MiniLM-L6-v2
  - small (~90 MB), fast, runs on your GPU or CPU, free, no API key
  - outputs 384 numbers per text
  - reads at most 256 tokens (~190 words) per text; anything longer is
    silently cut off. That's why Step 2 keeps chunks <= 200 words-ish.
"""

import warnings

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# transformers 4.44 prints a harmless FutureWarning about a setting that only
# changes in later versions. Hide it so it doesn't clutter the app's output.
warnings.filterwarnings("ignore", message=".*clean_up_tokenization_spaces.*")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_model = None  # loaded once, on first use (loading takes a few seconds)


def get_model():
    global _model
    if _model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _model = SentenceTransformer(MODEL_NAME, device=device)
    return _model


def embed_texts(texts, batch_size=32):
    """
    List of strings  ->  2-D numpy array of shape (len(texts), 384).
    Row i is the embedding of texts[i].

    normalize_embeddings=True scales every vector to length 1. Then the
    similarity of two vectors is just their dot product (see cosine_similarity).
    """
    model = get_model()
    vectors = model.encode(
        texts,
        batch_size=batch_size,            # embed 32 texts at a time (faster on GPU)
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=len(texts) > 100,
    )
    return vectors.astype(np.float32)


def embed_query(text):
    """One string -> one vector of shape (384,)."""
    return embed_texts([text])[0]


def cosine_similarity(a, b):
    """
    How similar are two vectors? Returns a number from -1 to 1:
       ~1   -> same meaning
       ~0   -> unrelated
      <0    -> opposite-ish (rare for text)
    Because our vectors are already length 1, cosine similarity is simply
    the dot product: multiply matching numbers and add them all up.
    """
    return float(np.dot(a, b))


if __name__ == "__main__":
    # Try it:  python -m rag.embeddings
    question = "Which planet is the hottest?"
    candidates = [
        "Venus has surface temperatures around 465 degrees Celsius.",  # same meaning, few shared words
        "Mars has the largest volcano in the Solar System.",           # same topic (planets), different fact
        "Voyager 1 was launched by NASA in 1977.",                     # space, but unrelated
        "I like eating pizza on Fridays.",                             # completely unrelated
    ]

    q_vec = embed_query(question)
    c_vecs = embed_texts(candidates)

    print(f"Each embedding has {q_vec.shape[0]} numbers. First 5 of the question's:")
    print(np.round(q_vec[:5], 3), "\n")

    print(f'Question: "{question}"\n')
    for text, vec in zip(candidates, c_vecs):
        print(f"{cosine_similarity(q_vec, vec):.3f}  {text}")
```

### `rag/vector_store.py`

```python
"""
STEP 3b of the RAG pipeline: THE VECTOR STORE (our own mini vector database)
============================================================================

Goal: keep every chunk next to its embedding, and save them to disk so we
only embed our documents ONCE, not every time we ask a question.

    chunks  --->  embed  --->  VectorStore  --->  saved in  vector_db/
                                 |
                                 |  vectors:  N x 384 numpy array (row i = chunk i's embedding)
                                 |  texts:    N chunk texts
                                 |  metadata: N metadata dicts

The three lists are kept "in line": position i in each one belongs to the
same chunk. That alignment is the whole trick: find the best row in
`vectors`, and the same index gives you its text and its source.

We build this from scratch with numpy so you can see what a vector database
really does. Later we'll swap in a real one (Chroma / FAISS / Qdrant), which
does the same job faster and with more features.
"""

import json
from pathlib import Path

import numpy as np

from rag.chunking import chunk_documents
from rag.embeddings import embed_texts
from rag.loaders import load_directory


class VectorStore:
    def __init__(self, dim=384):
        self.vectors = np.zeros((0, dim), dtype=np.float32)  # 0 rows to start
        self.texts = []
        self.metadata = []

    def __len__(self):
        return len(self.texts)

    def add_documents(self, documents):
        """Embed a list of Documents (chunks) and append them to the store."""
        if not documents:
            return
        texts = [doc.text for doc in documents]
        new_vectors = embed_texts(texts)

        self.vectors = np.vstack([self.vectors, new_vectors])  # stack new rows underneath
        self.texts.extend(texts)
        self.metadata.extend(doc.metadata for doc in documents)

    # ---- saving & loading -------------------------------------------------
    # vectors   -> vectors.npy   (numpy's fast binary format)
    # texts+meta -> chunks.json  (human-readable, open it and look!)

    def save(self, folder="vector_db"):
        folder = Path(folder)
        folder.mkdir(exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        records = [{"text": t, "metadata": m} for t, m in zip(self.texts, self.metadata)]
        (folder / "chunks.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder="vector_db"):
        folder = Path(folder)
        store = cls()
        store.vectors = np.load(folder / "vectors.npy")
        records = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        store.texts = [r["text"] for r in records]
        store.metadata = [r["metadata"] for r in records]
        return store


def build_index(data_folder="data", db_folder="vector_db", chunk_size=200, overlap=40):
    """The full indexing pipeline: Step 1 -> Step 2 -> Step 3, saved to disk."""
    documents = load_directory(data_folder)                    # Step 1: load
    chunks = chunk_documents(documents, chunk_size, overlap)   # Step 2: chunk
    store = VectorStore()
    store.add_documents(chunks)                                # Step 3: embed + store
    store.save(db_folder)
    return store


if __name__ == "__main__":
    # Try it:  python -m rag.vector_store
    store = build_index()
    print(f"Indexed {len(store)} chunks -> vector_db/")
    print(f"vectors array shape: {store.vectors.shape}   (rows = chunks, columns = numbers per embedding)\n")

    # Prove that saving + loading gives back exactly the same data.
    loaded = VectorStore.load()
    print("Reloaded from disk:", len(loaded), "chunks,",
          "vectors identical:", np.array_equal(store.vectors, loaded.vectors))
    print("\nChunk 0 metadata:", loaded.metadata[0])
    print("Chunk 0 text:    ", loaded.texts[0].replace("\n", " | "))
    print("Chunk 0 vector:  ", np.round(loaded.vectors[0][:5], 3), "... (384 numbers)")
```

### `rag/retriever.py`

```python
"""
STEP 4 of the RAG pipeline: RETRIEVAL
=====================================

Goal: given a question, find the k chunks whose MEANING is closest to it.

    "Which planet is the hottest?"
            |
            v  embed (same model as Step 3!)
       question vector (384 numbers)
            |
            v  compare with EVERY stored chunk vector  ->  one score per chunk
       [0.21, 0.08, 0.55, 0.12, ...]
            |
            v  sort, keep the top k
       best chunks + their sources  --->  (Step 5 gives these to the LLM)

This is the "R" in RAG: Retrieval.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rag.embeddings import embed_query
from rag.vector_store import VectorStore, build_index


@dataclass
class SearchResult:
    text: str
    metadata: dict
    score: float  # cosine similarity: higher = closer in meaning


def search(store, question, k=3, min_score=0.0):
    """
    Return the k most similar chunks to `question`, best first.
    Chunks scoring below `min_score` are dropped, so a question about
    something not in your documents can return fewer than k (or zero) results.
    """
    if len(store) == 0:
        return []

    # 1. Turn the question into a vector with the SAME model used for the chunks.
    q_vec = embed_query(question)                    # shape (384,)

    # 2. Score every chunk at once with one matrix multiplication.
    #    (N x 384) @ (384,)  ->  (N,)   i.e. one dot product per row.
    #    Vectors are normalized, so each dot product IS the cosine similarity.
    scores = store.vectors @ q_vec

    # 3. Indices of the k highest scores, best first.
    #    argsort sorts low -> high, [::-1] flips it to high -> low.
    k = min(k, len(store))
    top_indices = np.argsort(scores)[::-1][:k]

    # 4. Use each index to look up the text and metadata (the "aligned lists"
    #    trick from Step 3) and drop weak matches.
    results = []
    for i in top_indices:
        if scores[i] < min_score:
            break  # sorted best-first, so everything after this is lower too
        results.append(SearchResult(
            text=store.texts[i],
            metadata=store.metadata[i],
            score=float(scores[i]),
        ))
    return results


def load_or_build_store(data_folder="data", db_folder="vector_db"):
    """Load the saved index if it exists; otherwise build it (Steps 1-3) first."""
    if (Path(db_folder) / "vectors.npy").exists():
        return VectorStore.load(db_folder)
    return build_index(data_folder, db_folder)


def format_source(metadata):
    """{'source': 'data\\planets.csv', 'row': 4, ...}  ->  'planets.csv, row 4'"""
    name = Path(metadata["source"]).name
    for key in ("page", "row", "record"):
        if key in metadata:
            return f"{name}, {key} {metadata[key]}"
    return name


if __name__ == "__main__":
    # Try it:  python -m rag.retriever
    store = load_or_build_store()
    print(f"Searching {len(store)} chunks\n")

    questions = [
        "Which planet is the hottest?",              # answer is in the text file
        "How many moons does Mars have?",            # answer is a CSV row
        "What did India send to the Moon?",          # answer is a JSON record (says ISRO, not India!)
        "Which planet has the most moons?",          # needs COMPARING rows -> watch what happens
        "What is the capital of France?",            # not in our data at all
    ]

    for q in questions:
        print(f'Q: "{q}"')
        for r in search(store, q, k=3):
            preview = r.text.replace("\n", " | ")[:90]
            print(f"   {r.score:.3f}  [{format_source(r.metadata)}]  {preview}")
        print()
```

### `rag/generator.py`

```python
"""
STEP 5 of the RAG pipeline: GENERATION
======================================

Goal: give the LLM the question + the retrieved chunks, and get back an
answer that is based ONLY on those chunks, with citations.

    question + top-k chunks  --->  build_prompt()  --->  Gemini  --->  answer [1][2]

This is the "G" in RAG: Generation.

Why not just ask the LLM directly?
  - It has never seen YOUR documents, so it can't answer from them.
  - When it doesn't know, it may confidently make something up ("hallucinate").
RAG fixes both: we put the relevant text right in front of it and tell it to
answer only from that text, and to say so when the answer isn't there.

This is the ONLY file that knows which LLM we use. To switch to Claude, OpenAI
or a local model later, only generate_answer() changes.
"""

import os
import sys

from dotenv import load_dotenv
from google import genai
from google.genai import types

from rag.retriever import format_source

load_dotenv()  # reads key=value lines from the .env file into os.environ

# A fast Flash model with a free tier. Google renames models often: if this
# one disappears, run `python -m rag.generator --list-models` and put another
# name in your .env file as GEMINI_MODEL=...
DEFAULT_MODEL = "gemini-3.8-flash"

# The "rules" for the LLM. A system instruction applies to the whole
# conversation and is weighted more strongly than the normal prompt text.
SYSTEM_INSTRUCTION = """You answer questions using ONLY the numbered sources provided.
Rules:
- Every fact in your answer must come from the sources.
- You may use general knowledge only to UNDERSTAND the question and connect
  it to the sources (for example, knowing that ISRO is India's space agency),
  never to add facts the sources don't state.
- After every fact, cite the source number in square brackets, like [1] or [2][3].
- If the sources do not contain the answer, reply exactly:
  "I couldn't find the answer in the provided documents."
- Be concise and direct."""

_client = None


def get_client():
    """Create the Gemini client once (same lazy-loading idea as Step 3's model)."""
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and put "
                "your key from aistudio.google.com in it."
            )
        _client = genai.Client(
            api_key=api_key,
            # Automatically retry when Google is busy (503) or we hit the
            # free-tier rate limit (429): wait 2s, then 4s, 8s... up to 5 tries.
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(
                    attempts=5,
                    initial_delay=2.0,
                    max_delay=30.0,
                    http_status_codes=[429, 500, 503],
                ),
            ),
        )
    return _client


def build_prompt(question, results):
    """
    Turn the question + retrieved chunks into one block of text:

        Sources:
        [1] (planets.csv, row 4)
        name: Mars ...

        [2] (solar_system.txt)
        The Solar System formed ...

        Question: How many moons does Mars have?

    Numbering the sources lets the LLM cite them as [1], [2], and lets us map
    each number back to a real file and page afterwards.
    """
    if not results:
        sources = "(no relevant sources were found)"
    else:
        blocks = [
            f"[{n}] ({format_source(r.metadata)})\n{r.text}"
            for n, r in enumerate(results, start=1)
        ]
        sources = "\n\n".join(blocks)
    return f"Sources:\n{sources}\n\nQuestion: {question}"


def generate_answer(question, results, model=None, temperature=0.2):
    """
    Send the prompt to Gemini and return the answer text.

    temperature controls randomness: 0 = always pick the most likely words
    (factual, repeatable), 1+ = more creative. For answering from documents
    we want low.
    """
    client = get_client()
    response = client.models.generate_content(
        model=model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
        contents=build_prompt(question, results),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=temperature,
        ),
    )
    return (response.text or "").strip()


def list_models():
    """Print the models your API key can use for text generation."""
    for m in get_client().models.list():
        if "generateContent" in (m.supported_actions or []):
            print(m.name)


if __name__ == "__main__":
    # python -m rag.generator              -> show the prompt for a sample question (no API call)
    # python -m rag.generator --list-models -> list models your key can use
    if "--list-models" in sys.argv:
        list_models()
    else:
        from rag.retriever import load_or_build_store, search

        store = load_or_build_store()
        question = "How many moons does Mars have?"
        print(build_prompt(question, search(store, question, k=3)))
```

### `rag/pipeline.py`

```python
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
After adding or changing files in data/, delete the vector_db/ folder so the
index is rebuilt.
"""

from rag.generator import generate_answer
from rag.retriever import format_source, load_or_build_store, search

TOP_K = 4         # how many chunks to give the LLM
MIN_SCORE = 0.3   # ignore chunks less similar than this (see Step 4)


def ask(store, question, k=TOP_K, min_score=MIN_SCORE):
    """Retrieve, then generate. Returns (answer, results) so callers can show sources."""
    results = search(store, question, k=k, min_score=min_score)
    answer = generate_answer(question, results)
    return answer, results


def main():
    print("Loading index...")
    store = load_or_build_store()
    print(f"Ready: {len(store)} chunks indexed. Ask a question (or 'exit').\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break
        if not question:
            continue

        try:
            answer, results = ask(store, question)
        except Exception as e:  # e.g. no API key, no internet, rate limit hit
            print(f"Error: {e}\n")
            continue

        print(f"\nAI: {answer}\n")
        if results:
            print("Sources:")
            for n, r in enumerate(results, start=1):
                print(f"  [{n}] {format_source(r.metadata)}  (score {r.score:.2f})")
        print()


if __name__ == "__main__":
    main()
```

### `requirements.txt`

```text
PyPDF2>=3.0.0
pdfplumber>=0.10.0
edge-tts>=6.1.0
transformers==4.44.2
sentencepiece>=0.2.0
pygame>=2.5.0
sentence-transformers>=3.0,<4  # 4.x+ needs transformers 5, which would break the pin above
google-genai>=3.0
python-dotenv>=1.0

--extra-index-url https://download.pytorch.org/whl/cu126
torch==2.14.0
```

### `.gitignore`

```text
.venv/
__pycache__/
*.pyc
*.mp3
vector_db/
.env
```

### `.env.example`

```text
# Copy this file to ".env" (same folder) and fill in your values.
# .env is in .gitignore, so your real key never goes to GitHub.

# Get a key at https://aistudio.google.com  ->  "Get API key"
GEMINI_API_KEY=paste-your-key-here

# Optional: which Gemini model to use. List the ones your key can use with:
#   python -m rag.generator --list-models
# GEMINI_MODEL=gemini-3.8-flash
```

### `data/solar_system.txt`

```text
The Solar System formed about 4.6 billion years ago from the collapse of a giant molecular cloud. Most of its mass is in the Sun, and most of the remaining mass is in Jupiter.

The four inner planets, Mercury, Venus, Earth and Mars, are rocky terrestrial planets. The four outer planets are giants: Jupiter and Saturn are gas giants, while Uranus and Neptune are ice giants.

Venus is the hottest planet, with surface temperatures around 465 degrees Celsius, because its thick carbon dioxide atmosphere traps heat. Mars has the largest volcano in the Solar System, Olympus Mons, which is about three times the height of Mount Everest.
```

### `data/planets.csv`

```csv
name,type,moons,distance_from_sun_million_km
Mercury,terrestrial,0,57.9
Venus,terrestrial,0,108.2
Earth,terrestrial,1,149.6
Mars,terrestrial,2,227.9
Jupiter,gas giant,95,778.5
```

### `data/missions.json`

```json
[
  {"mission": "Voyager 1", "agency": "NASA", "launched": 1977, "targets": ["Jupiter", "Saturn"], "status": "active, in interstellar space"},
  {"mission": "Chandrayaan-3", "agency": "ISRO", "launched": 2023, "targets": ["Moon"], "status": "landed near the lunar south pole"},
  {"mission": "Juno", "agency": "NASA", "launched": 2011, "targets": ["Jupiter"], "status": "orbiting Jupiter"}
]
```

