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
