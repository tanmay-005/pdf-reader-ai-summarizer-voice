"""
STEP 1 of the RAG pipeline: LOADING DATA
=========================================

Goal: turn any file (PDF, TXT, CSV, JSON, and since Phase 2.1 Word, Excel,
PowerPoint and HTML) into a list of `Document` objects.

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
# PHASE 2.1: OFFICE FILES AND WEB PAGES
# The same two ideas as above, applied to richer formats:
#   - prose is split at its NATURAL boundaries (Word headings, slides), so a
#     citation can say WHERE: "telescopes.docx, section James Webb ..."
#   - tables become one Document per row, in "key: value" text, like CSV.
# ---------------------------------------------------------------------------

def table_rows_to_docs(numbered_rows, path, file_type, location):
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
            text=record_to_text(record),
            metadata={"source": str(path), "type": file_type, **location, "row": row_number},
        ))
    return docs


def load_docx(path):
    """
    Word documents have no fixed pages (page breaks depend on the screen and
    printer), so we split at HEADINGS instead: one Document per section.
    Each table becomes one Document per row.
    """
    word = docx.Document(path)
    docs = []
    section, lines = "(start)", []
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
            docs.extend(table_rows_to_docs(enumerate(rows, start=0), path, "docx", {"table": table_number}))
            continue

        text = block.text.strip()
        if not text:
            continue
        style = block.style.name if block.style is not None else ""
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
# Tags that hold one block of readable content each.
HTML_BLOCKS = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "td", "th", "pre", "blockquote"]


def load_html(path):
    """
    A saved web page: throw away menus, scripts and footers, keep the readable
    text. One Document per page; the <title> is kept in the metadata.
    """
    soup = BeautifulSoup(Path(path).read_text(encoding="utf-8", errors="ignore"), "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    for tag in soup(HTML_NOISE):
        tag.decompose()                          # delete the tag and everything inside it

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
    ".md": load_text,
    ".csv": load_csv,
    ".json": load_json,
    ".docx": load_docx,
    ".xlsx": load_xlsx,
    ".pptx": load_pptx,
    ".html": load_html,
    ".htm": load_html,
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
