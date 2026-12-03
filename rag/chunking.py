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
