"""
STEP 1 of the RAG pipeline: LOADING DATA
=========================================

Goal: turn any file (PDF, TXT, CSV, JSON, and since Phase 2.1 Word, Excel,
PowerPoint and HTML, since Phase 2.3 scanned PDFs and images via OCR) into a
list of `Document` objects.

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
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import docx                         # python-docx: Word .docx
import openpyxl                     # Excel .xlsx
import pdfplumber
import pptx                         # python-pptx: PowerPoint .pptx
from bs4 import BeautifulSoup       # beautifulsoup4: HTML web pages
from docx.table import Table


@dataclass
class Document:
    text: str
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# UNSTRUCTURED data: free-flowing text with no fixed schema (PDF, TXT, MD).
# We just need to pull the raw text out.
# ---------------------------------------------------------------------------

# --- PDF (improved in Phase 2.2) -------------------------------------------
# A PDF doesn't store paragraphs, columns or tables. It stores WORDS placed at
# x/y positions on the page, plus lines that are drawn. Plain extract_text()
# reads straight across the page, so it:
#   - interleaves two columns line by line,
#   - flattens tables into "PSLV ISRO 44 1993" (which number is the height?),
#   - forgets which lines were headings.
# The functions below rebuild that structure from the word positions.

HEADING_SIZE_RATIO = 1.2   # a line this much bigger than body text is a heading
SIZE_TOLERANCE = 0.99      # Phase 3.2: 11.955 pt counts as 12 (= 1.2 x 10 pt body text)
BOLD_FONT = re.compile(r"bold|medi|semi|black|heavy|demi", re.IGNORECASE)
SECTION_NUMBER = re.compile(r"^\d+(\.\d+)*\.?$")    # "3", "3.2", "3.2.1", "4."


def is_bold_numbered(line):
    """Phase 3.2: a short, fully bold line that starts with a section number
    ("3.2.1 Scaled Dot-Product Attention") is a heading, even at body size.
    Papers often use bold, not bigger letters, for sub-headings."""
    if len(line) < 2 or len(line) > 12 or not SECTION_NUMBER.match(line[0]["text"]):
        return False
    return all(BOLD_FONT.search(w.get("fontname", "")) for w in line)
LINE_TOLERANCE = 3         # words whose tops differ by <= 3pt are on the same line
GUTTER_HALF_WIDTH = 6      # a column gap must be >= 12pt wide (a word space is ~3pt)


def crosses(line, x):
    """True if any word of the line comes within GUTTER_HALF_WIDTH of position x."""
    return any(w["x0"] - GUTTER_HALF_WIDTH <= x <= w["x1"] + GUTTER_HALF_WIDTH for w in line)


def body_font_size(pdf):
    """The most common font size in the whole PDF = the size of normal body text."""
    sizes = Counter(round(char["size"], 1) for page in pdf.pages for char in page.chars)
    return sizes.most_common(1)[0][0] if sizes else 0


def group_into_lines(words):
    """
    Words (each with x0, x1, top, size, text) -> lines, top to bottom.
    A "line" here spans the WHOLE page width, so on a two-column page one
    line holds words from both columns. find_gutter() separates them.
    """
    lines = []
    for word in sorted(words, key=lambda w: (w["top"], w["x0"])):
        # Same line if the tops are within 3pt, or within half the text height
        # (OCR boxes on a slightly tilted scan don't line up exactly).
        tolerance = max(LINE_TOLERANCE, word["size"] * 0.5)
        if lines and abs(word["top"] - lines[-1][0]["top"]) <= tolerance:
            lines[-1].append(word)
        else:
            lines.append([word])
    return [sorted(line, key=lambda w: w["x0"]) for line in lines]


def find_gutter(lines, page_width):
    """
    Look for the empty vertical strip between two columns (the "gutter").
    Try every x position in the middle 40% of the page; the best one is where
    the MOST lines have words on both sides and nothing crossing it.
    Returns that x, or None for a one-column page.
    """
    best_x, best_count = None, 0
    for x in range(int(page_width * 0.3), int(page_width * 0.7)):
        count = 0
        for line in lines:
            left = any(w["x1"] < x for w in line)
            right = any(w["x0"] > x for w in line)
            if left and right and not crosses(line, x):
                count += 1
        if count > best_count:
            best_x, best_count = x, count
    return best_x if best_count >= 3 else None   # 3+ lines: a real column layout, not chance


def reading_order(lines, gutter):
    """
    Put lines in the order a person reads them.
    One column: unchanged. Two columns: lines that cross the gutter (a title
    or an intro running across the page) stay where they are; each run of
    lines between them is read LEFT column first, then RIGHT column.
    """
    if gutter is None:
        return lines
    ordered, left, right = [], [], []

    def flush():
        ordered.extend(left)
        ordered.extend(right)
        left.clear()
        right.clear()

    for line in lines:
        if crosses(line, gutter):                     # spans the page (title, intro)
            flush()
            ordered.append(line)
        else:
            left_part = [w for w in line if w["x1"] < gutter]
            right_part = [w for w in line if w["x0"] > gutter]
            if left_part:
                left.append(left_part)
            if right_part:
                right.append(right_part)
    flush()
    return ordered


def looks_like_data(row):
    """A header row is all labels; a data row usually has a number in it."""
    return any(any(ch.isdigit() for ch in cell) for cell in row if cell)


def join_lines(lines):
    """Join wrapped lines back into running text ("...the habit-" + "able zone")."""
    text = ""
    for line in lines:
        if text.endswith("-"):
            text += LINE_BREAK + line    # a word broken across lines: no space;
                                         # repair_hyphens() decides about the hyphen later
        else:
            text += (" " if text else "") + line
    return text


LINE_BREAK = "\u0001"   # marks "a line ended here, after a hyphen" until repair_hyphens()
BROKEN_WORD = re.compile(r"([^\W\d_]+)-[\u0001\n]([^\W\d_]+)")      # "computa-|tions"


@lru_cache(maxsize=1)
def common_words():
    """The whole words in the embedding model's vocabulary (about 20,000, already on disk)."""
    from rag.embeddings import get_model
    return {w for w in get_model().tokenizer.get_vocab() if w.isalpha()}


def repair_hyphens(docs):
    """
    Long-document fix (2026-12-21): a hyphen at a line end is one of two things:
        "computa-|tions"   the printer split a word    -> "computations"
        "wind-|tunnel"     a real hyphen               -> "wind-tunnel"
    The rest of the document usually shows which one: we count how often it
    writes "computations" and how often "computa-tions" INSIDE a line. With no
    clue there, a common English word is joined; two halves that are words
    themselves keep the hyphen ("mean-squared"); anything else is joined.
    """
    if not any(BROKEN_WORD.search(d.text) for d in docs):
        for d in docs:
            d.text = d.text.replace(LINE_BREAK, "")
        return docs
    # Count only words that are NOT part of a line-end split.
    whole = " ".join(BROKEN_WORD.sub(" ", d.text) for d in docs).lower()
    words = Counter(re.findall(r"[^\W\d_]+", whole))
    hyphenated = Counter(re.findall(r"(?=\b([^\W\d_]+-[^\W\d_]+)\b)", whole))

    def decide(match):
        first, second = match.groups()
        kept, joined = f"{first}-{second}", first + second
        capitals = first.isupper() and second.isupper()  # "CON-|FIGURATION" is a split too
        if not second[0].islower() and not capitals:     # "Spearman-|Brown", "Multi-|Genre"
            return kept
        a, b = hyphenated[kept.lower()], words[joined.lower()]
        if a != b:
            return kept if a > b else joined
        if joined.lower() in common_words():
            return joined
        known = lambda w: words[w.lower()] or w.lower() in common_words()
        return kept if known(first) and known(second) else joined      # "mean-|squared"

    for d in docs:
        d.text = BROKEN_WORD.sub(decide, d.text).replace(LINE_BREAK, "")
    return docs


def words_to_docs(words, page_width, body_size, section, metadata,
                  size_key="size", heading_ratio=HEADING_SIZE_RATIO):
    """
    The shared second half of PDF and OCR reading:
        positioned words -> lines -> reading order (columns) -> sections at headings.

    words          pdfplumber words OR OCR boxes: dicts with text, x0, x1, top, size
    body_size      normal text's value of `size_key`; a line >= heading_ratio x this is a heading
    section        the section we're in when this page starts (from the previous page)
    metadata       copied into every Document, e.g. {"source": ..., "type": "pdf", "page": 3}
    size_key       which number decides "big text": the font "size" for real PDF
                   text, "char_width" for OCR (see rag/ocr.py)

    Returns (documents, section): the section is handed on to the next page.
    """
    lines = group_into_lines(words)
    lines = reading_order(lines, find_gutter(lines, page_width))

    docs, body_lines = [], []

    def close_section():
        if body_lines:
            text = join_lines(body_lines)
            docs.append(Document(
                text=f"{section}\n{text}" if section else text,
                metadata={**metadata, **({"section": section} if section else {})},
            ))
            body_lines.clear()

    for line in lines:
        text = " ".join(w["text"] for w in line)
        size = max(w[size_key] for w in line)
        big = body_size and size >= body_size * heading_ratio * SIZE_TOLERANCE and len(line) <= 12
        if big or is_bold_numbered(line):
            close_section()
            section = text
        else:
            body_lines.append(text)
    close_section()                                    # the page ends: save what we have
    return docs, section


# --- OCR (Phase 2.3) ---------------------------------------------------------
MIN_TEXT_CHARS = 20   # a PDF page with fewer real characters than this, plus an image, is a scan
OCR_DPI = 300         # render scanned pages at this resolution before OCR (measured: best of 150-400)


OCR_HEADING_RATIO = 1.4   # heading letters >= 1.4x wider than body letters (measured: 1.6-2.1 vs <= 1.2)


def ocr_body_size(words):
    """Typical character width on an OCR'd page: the median (headings are few, so they don't move it)."""
    widths = sorted(w["char_width"] for w in words)
    return widths[len(widths) // 2] if widths else 0


def ocr_words_to_docs(words, page_width, section, metadata):
    """words_to_docs with the OCR settings: headings found by character width."""
    return words_to_docs(words, page_width, ocr_body_size(words), section, metadata,
                         size_key="char_width", heading_ratio=OCR_HEADING_RATIO)


def ocr_metadata(confidence):
    """Mark OCR'd Documents, so we always know the text may contain recognition mistakes."""
    return {"ocr": True, "ocr_confidence": round(confidence, 2)}


def looks_glued(words):
    """Phase 3.2 fix: True if many 'words' are really several words joined
    together ("Recurrentmodelstypicallyfactor..."). pdfplumber joins letters
    that are closer than x_tolerance (3 points); some fonts set the spaces
    between words narrower than that."""
    letters = sum(len(w["text"]) for w in words)
    glued = sum(len(w["text"]) for w in words if len(w["text"]) > 25)
    return letters > 0 and glued / letters > 0.15


TOUCHING = 0.1   # x font size: a smaller gap is no space (real word spaces are about 0.2-0.3)


def join_touching(words):
    """2026-12-20 fix: pdfplumber starts a new "word" wherever the FONT changes
    (we ask for fontname, for the bold headings). In LaTeX math, digits and
    the dot come from different fonts, so "28.4" came out as "28", ".", "4" and
    the text said "28 . 4" (also "O (n)", "CoRR ,"). The pieces touch: the gap
    is 0.0-0.4 points, while a space is 2.1 points or more (measured on the
    attention paper). So pieces on the same line with a gap under TOUCHING x
    the font size are one word again. The first piece keeps its font."""
    joined = []
    for line in group_into_lines(words):      # left to right in each line
        start = len(joined)
        for word in line:
            last = joined[-1] if len(joined) > start else None
            if (last and abs(word["top"] - last["top"]) <= 1      # not a superscript or subscript
                    and abs(word["x0"] - last["x1"]) < TOUCHING * last["size"]):   # touching or overlapping a little
                joined[-1] = {**last, "text": last["text"] + word["text"], "x1": word["x1"]}
            else:
                joined.append(word)
    return joined


def extract_page_words(page):
    """Words with their font size. If the normal rule joins words, read the
    page again with a smaller gap (1 point). Other PDFs are not changed.
    Pieces of one word split by a font change are joined again."""
    words = page.extract_words(extra_attrs=["size", "fontname"])
    if looks_glued(words):
        words = page.extract_words(extra_attrs=["size", "fontname"], x_tolerance=1)
    return join_touching(words)


EDGE = 0.12              # page furniture is in the top or bottom 12% of a page
MIN_REPEATS = 3          # ... on at least 3 pages
MIN_REPEAT_SHARE = 0.25  # ... and on at least a quarter of the pages
MAX_SIDEWAYS = 0.10      # sideways characters: noise if they are under 10% of the page


def without_sideways(page):
    """Drop the few sideways characters of a normal page (the arXiv stamp in the
    margin, axis labels of a chart). A page that is mostly sideways is kept."""
    sideways = sum(not c.get("upright", True) for c in page.chars)
    if not 0 < sideways < MAX_SIDEWAYS * len(page.chars):
        return page
    return page.filter(lambda o: o["object_type"] != "char" or o.get("upright", True))


def drop_page_furniture(pages):
    """
    Long-document fix (2026-12-21): remove running headers, footers and page
    numbers. pages = [(page number, page height, words), ...]; returns the
    words of each page without them. Only lines at a page edge can go:
      - the same text on many pages, digits ignored: "Page 7", "NIST AI 100-1"
      - a number alone that counts with the pages (number - page is the same
        on many pages), so a lone number from a table or a chart stays
    """
    needed = max(MIN_REPEATS, MIN_REPEAT_SHARE * len(pages))
    edge_lines, seen = [], Counter()
    for number, height, words in pages:
        found = []
        for line in group_into_lines(words):
            if EDGE * height < line[0]["top"] < (1 - EDGE) * height:
                continue
            text = " ".join(w["text"] for w in line)
            key = int(text) - number if re.fullmatch(r"[0-9]{1,4}", text) else re.sub(r"\d+", "#", text)
            found.append((key, line))
        seen.update({key for key, _ in found})           # count each page once
        edge_lines.append(found)

    cleaned = []
    for (_, _, words), found in zip(pages, edge_lines):
        drop = {id(w) for key, line in found if seen[key] >= needed for w in line}
        cleaned.append([w for w in words if id(w) not in drop])
    return cleaned


def load_pdf(path):
    """
    Phase 2.2: a smarter PDF loader.
      - Tables (found from their ruled lines) -> one Document per row, like
        CSV:  "space_report.pdf, page 2, table 1, row 3"
      - Two-column pages are read left column first, then right.
      - Big-font lines are headings; text is split into sections, so a
        citation can say "space_report.pdf, section Exoplanets, page 1".
        A section that continues onto the next page keeps its name.
      - A table that runs onto the next page without repeating its header
        row keeps the column names from the previous page.
    Phase 2.3: a page with no text layer but an image (a scan) is read with
    OCR, then goes through the same column/heading steps.
    """
    docs, pages = [], []        # pages: what we read first; sections are made after the last page
    with pdfplumber.open(path) as pdf:
        body_size = body_font_size(pdf)
        carried_header = None                           # column names of a table cut off by a page end

        for page_number, page in enumerate(pdf.pages, start=1):
            base = {"source": str(path), "type": "pdf", "page": page_number}

            # 0. A scanned page: no real text, just a picture -> OCR it.
            if len(page.chars) < MIN_TEXT_CHARS and page.images:
                from rag.ocr import ocr_image             # only loaded when a scan appears
                image = page.to_image(resolution=OCR_DPI).original
                words, confidence = ocr_image(image, scale=OCR_DPI / 72)   # back to PDF points
                pages.append((page, words, [], {**base, **ocr_metadata(confidence)} if words else None))
                carried_header = None
                continue
            # 1. Tables: one Document per row, then hide them from the text below.
            text_page = without_sideways(page)
            tables = page.find_tables()
            header = None
            table_docs = []
            for table_number, table in enumerate(tables, start=1):
                rows = [[cell or "" for cell in row] for row in table.extract()]
                if not rows:
                    continue
                is_continuation = (
                    table_number == 1 and carried_header is not None
                    and table.bbox[1] < page.height * 0.25          # starts near the top
                    and len(rows[0]) == len(carried_header)         # same number of columns
                    and looks_like_data(rows[0])                    # first row is data, not a header
                )
                if is_continuation:
                    rows = [carried_header] + rows
                header = rows[0]
                table_docs.extend(table_rows_to_docs(enumerate(rows, start=0), path, "pdf",
                                                     {"page": page_number, "table": table_number}))
                text_page = text_page.outside_bbox(table.bbox)
            # If the last table reaches the bottom of the page, it may continue on the next one.
            reaches_bottom = tables and tables[-1].bbox[3] > page.height * 0.75
            carried_header = header if reaches_bottom else None

            pages.append((page, extract_page_words(text_page), table_docs, base))   # Phase 3.2: repairs joined words

        # 2-3. Without page furniture: words -> lines in reading order -> sections at headings.
        cleaned = drop_page_furniture([(p.page_number, p.height, words) for p, words, _, _ in pages])
        section = None                                  # carries over to the next page
        for (page, _, table_docs, metadata), words in zip(pages, cleaned):
            docs.extend(table_docs)
            if not words:
                continue
            if metadata.get("ocr"):
                page_docs, section = ocr_words_to_docs(words, page.width, section, metadata)
            else:
                page_docs, section = words_to_docs(words, page.width, body_size, section, metadata)
            docs.extend(page_docs)
    return repair_hyphens(docs)


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")


def load_image(path):
    """
    A photo, screenshot or scanned image: OCR it, then rebuild lines, columns
    and headings exactly like a PDF page. Positions stay in pixels.
    """
    from PIL import Image
    from rag.ocr import ocr_image

    with Image.open(path) as image:
        width = image.width
        words, confidence = ocr_image(image)
    if not words:
        return []
    metadata = {"source": str(path), "type": "image", **ocr_metadata(confidence)}
    docs, _ = ocr_words_to_docs(words, width, None, metadata)
    repair_hyphens(docs)
    return docs


def load_text(path):
    """Plain .txt files: the whole file becomes one Document."""
    text = Path(path).read_text(encoding="utf-8")
    return [Document(text=text, metadata={"source": str(path), "type": "text"})]


MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def load_markdown(path, split_headings=True):
    """
    Phase 3.2: Markdown files are split at their HEADINGS, like Word files:
    one Document per section, with its own heading as the first line.

        # Handbook            ->  heading_path "Handbook"
        ## 2. Modules         ->  heading_path "Handbook > 2. Modules"
        ### 2.1 Greenhouse    ->  heading_path "Handbook > 2. Modules > 2.1 Greenhouse"

    metadata "section" is the section's own heading (for citations);
    "heading_path" is the whole path (the chunker puts it in every chunk).
    Lines inside ``` code blocks are never headings.
    split_headings=False: the whole file is one Document (as before Phase 3.2).
    """
    text = Path(path).read_text(encoding="utf-8")
    if not split_headings:
        return [Document(text=text, metadata={"source": str(path), "type": "text"})]
    docs, path_parts, lines = [], [], []      # path_parts: [(level, heading), ...]
    in_code = False

    def close_section():
        body = "\n".join(lines).strip()
        heading = path_parts[-1][1] if path_parts else None
        if body and body != heading:          # skip a section that is only its heading
            metadata = {"source": str(path), "type": "text"}
            if heading:
                metadata["section"] = heading
                metadata["heading_path"] = " > ".join(h for _, h in path_parts)
            docs.append(Document(text=body, metadata=metadata))

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else MD_HEADING.match(line)
        if match:
            close_section()
            level, heading = len(match.group(1)), match.group(2).strip()
            path_parts = [(l, h) for l, h in path_parts if l < level] + [(level, heading)]
            lines = [heading]                 # the heading stays the first line, as in load_docx
        else:
            lines.append(line)
    close_section()
    return docs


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
# PHASE 2.1: OFFICE FILES AND WEB PAGES
# The same two ideas as above, applied to richer formats:
#   - prose is split at its NATURAL boundaries (Word headings, slides), so a
#     citation can say WHERE: "telescopes.docx, section James Webb ..."
#   - tables become one Document per row, in "key: value" text, like CSV.
# ---------------------------------------------------------------------------

def table_rows_to_docs(numbered_rows, path, file_type, location, title=""):
    """
    Turn a table into one Document per data row, exactly like load_csv.
    Shared by Word and Excel. The first non-empty row holds the column names.

    numbered_rows = [(row_number, values), ...]. Each loader decides the
    numbering, so citations match what you see when you open the file:
        Excel: the real sheet row (column names on row 1, data from row 2)
        Word:  0 for the column names, data rows 1, 2, 3...

        [(1, ["moon", "planet"]), (2, ["Io", "Jupiter"])]
        ->  [Document("moon: Io\nplanet: Jupiter", {..., "row": 2})]

    `location` is extra metadata saying where the table is, e.g.
    {"sheet": "Moons"} for Excel or {"table": 1} for Word.
    Empty cells are left out, and empty rows are skipped.
    `title` (Long-document fix, 2026-12-21) is written above every row. The row
    "Median (electrons) / 95K 1.0 V: 5.34" does not say the median of WHAT;
    a reader sees that in the title above the table, but search sees one chunk.
    """
    numbered_rows = [(n, r) for n, r in numbered_rows if any(c not in (None, "") for c in r)]
    if not numbered_rows:
        return []
    header = [str(h).strip() if h not in (None, "") else f"column_{i}"
              for i, h in enumerate(numbered_rows[0][1], start=1)]
    docs = []
    for row_number, row in numbered_rows[1:]:
        record = {h: v for h, v in zip(header, row) if v not in (None, "")}
        docs.append(Document(
            text=(f"{title}\n" if title else "") + record_to_text(record),
            metadata={"source": str(path), "type": file_type, **location, "row": row_number},
        ))
    return docs


TABLE_CAPTION = re.compile(r"^table\s+\w+", re.IGNORECASE)    # "Table 7. Total Noise Statistics"


def load_docx(path):
    """
    Word documents have no fixed pages (page breaks depend on the screen and
    printer), so we split at HEADINGS instead: one Document per section.
    Each table becomes one Document per row, with the table's title above it:
    its caption if the paragraph just before it is one, else the section heading.
    """
    word = docx.Document(path)
    docs = []
    section, lines = "(start)", []
    caption = ""                 # the last paragraph, if it is a table caption
    table_number = 0

    def close_section():
        text = "\n".join(lines).strip()
        if text and text != section:   # skip a section that is only its heading (e.g. heading + table)
            docs.append(Document(
                text=text,
                metadata={"source": str(path), "type": "docx", "section": section},
            ))

    # iter_inner_content() walks paragraphs AND tables in reading order.
    for block in word.iter_inner_content():
        if isinstance(block, Table):
            table_number += 1
            rows = [[cell.text.strip() for cell in row.cells] for row in block.rows]
            # start=0: the column-name row is 0, so the first data row is "row 1"
            title = caption or (section if section != "(start)" else "")
            docs.extend(table_rows_to_docs(enumerate(rows, start=0), path, "docx", {"table": table_number}, title))
            caption = ""         # it belongs to this table only
            continue

        text = block.text.strip()
        if not text:
            continue
        style = block.style.name if block.style is not None else ""
        is_caption = TABLE_CAPTION.match(text) and ("caption" in style.lower() or len(text) < 150)
        caption = " ".join(text.split()) if is_caption else ""
        if style == "Title" or style.startswith("Heading"):
            close_section()                  # a heading ends the previous section...
            section, lines = text, [text]    # ...and starts a new one (heading kept as its first line)
        else:
            lines.append(text)
    close_section()
    return docs


def load_xlsx(path):
    """Every sheet is a table: first row = column names, one Document per row."""
    # data_only=True gives the computed VALUE of a formula cell (e.g. 42),
    # not the formula text ("=SUM(A1:A5)").
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    docs = []
    for sheet in workbook.worksheets:
        # Read from row 1 and number rows exactly like Excel does (empty rows
        # are still counted, then skipped), so "row 4" is row 4 on screen.
        rows = enumerate(sheet.iter_rows(min_row=1, values_only=True), start=1)
        docs.extend(table_rows_to_docs(rows, path, "xlsx", {"sheet": sheet.title}))
    workbook.close()
    return docs


def load_pptx(path):
    """One Document per slide: titles, text boxes, tables and speaker notes."""
    presentation = pptx.Presentation(path)
    docs = []
    for slide_number, slide in enumerate(presentation.slides, start=1):
        lines = []
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                lines.append(shape.text_frame.text.strip())
            elif shape.has_table:
                for row in shape.table.rows:
                    lines.append(" | ".join(cell.text.strip() for cell in row.cells))
        # Speaker notes often hold the details the slide only hints at.
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                lines.append(f"Notes: {notes}")
        if lines:
            docs.append(Document(
                text="\n".join(lines),
                metadata={"source": str(path), "type": "pptx", "slide": slide_number},
            ))
    return docs


# Tags that hold page "furniture", not content: menus, scripts, styling, footers.
HTML_NOISE = ["script", "style", "noscript", "nav", "header", "footer", "aside", "form"]
# Long-document fix (2026-12-21): the same furniture, marked by role or class.
# On a Wikipedia page the source list is about 30% of the text and the link
# boxes 10%; their titles matched questions better than the article did.
HTML_NOISE_MARKS = ", ".join([
    "[role=navigation]", ".navbox", ".sidebar",              # boxes with links to other pages
    ".references", "[role=doc-bibliography]", "[role=doc-endnotes]",   # the list of sources
    ".catlinks",                                             # the page categories at the end
    "sup.reference", ".mw-editsection",                      # "[12]" and "[edit]" in the text
])
# Tags that hold one block of readable content each.
HTML_BLOCKS = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "td", "th", "pre", "blockquote"]


def load_html(path):
    """
    A saved web page: throw away menus, scripts and footers, keep the readable
    text. One Document per page; the <title> is kept in the metadata.
    """
    soup = BeautifulSoup(Path(path).read_text(encoding="utf-8", errors="ignore"), "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    for tag in soup(HTML_NOISE) + soup.select(HTML_NOISE_MARKS):
        if not tag.decomposed:                   # already gone with its parent?
            tag.decompose()                      # delete the tag and everything inside it

    lines = []
    for block in soup.find_all(HTML_BLOCKS):
        if block.find_parent(HTML_BLOCKS):       # e.g. a <p> inside an <li>: already counted
            continue
        text = " ".join(block.get_text(" ").split())   # collapse spaces and line breaks
        if text:
            lines.append(text)
    if not lines:                                # page without those tags: take all text
        lines = [" ".join(soup.get_text(" ").split())]

    text = "\n".join(line for line in lines if line)
    if not text:
        return []
    return [Document(text=text, metadata={"source": str(path), "type": "html", "title": title})]


# ---------------------------------------------------------------------------
# Dispatcher: pick the right loader from the file extension.
# Adding a new file type later = write one function + add one line here.
# ---------------------------------------------------------------------------

LOADERS = {
    ".pdf": load_pdf,
    ".txt": load_text,
    ".md": load_markdown,
    ".csv": load_csv,
    ".json": load_json,
    ".docx": load_docx,
    ".xlsx": load_xlsx,
    ".pptx": load_pptx,
    ".html": load_html,
    ".htm": load_html,
    **{ext: load_image for ext in IMAGE_EXTENSIONS},   # Phase 2.3: OCR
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
