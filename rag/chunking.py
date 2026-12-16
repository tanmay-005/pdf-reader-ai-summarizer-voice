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

PHASE 3.1: TOKEN-BASED CHUNKING
The embedding model does not read words, it reads TOKENS (word pieces):
"Kestrel" -> "kest" + "##rel", "1.9" -> "1" + "." + "9". MiniLM reads at most
256 tokens and silently ignores the rest. A 200-word chunk of normal prose is
about 260-280 tokens, so its last sentences never reached the vector.
unit="tokens" measures chunk_size and overlap in the model's own tokens, so a
chunk always fits (chunk_size <= 254 = 256 minus the 2 special tokens).
"""

import os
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


def count_words(text):
    return len(text.split())


def count_tokens(text):
    """Phase 3.1: tokens as the embedding model counts them (loads the model once)."""
    from rag.embeddings import count_tokens as model_count   # here: chunking must not load the model for words
    return model_count(text)


COUNTERS = {"words": count_words, "tokens": count_tokens}

# The app's chunk settings. Phase 3.1 measured (python -m rag.eval_chunking):
# tokens 230/46 = about the same size as the old 200 words on English prose,
# but never longer than the 254 tokens the model reads. On 52 questions about
# long documents: hit@4 98% -> 100%, dense search alone 92% -> 98%.
# $env:RAG_CHUNK_UNIT="words" goes back to 200/40 words (for comparison).
def chunk_settings():
    """(unit, chunk_size, overlap) for the index."""
    if os.environ.get("RAG_CHUNK_UNIT", "tokens").lower() == "words":
        return "words", 200, 40
    return "tokens", 230, 46


def split_long_sentence(sentence, chunk_size, count=count_words):
    """Rare case: a single 'sentence' longer than chunk_size (e.g. a PDF table
    with no full stops). We have no choice but to cut it by words: add words
    until the next one would make the piece longer than chunk_size."""
    pieces, current = [], []
    for word in sentence.split():
        if current and count(" ".join(current + [word])) > chunk_size:
            pieces.append(" ".join(current))
            current = []
        current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_text(text, chunk_size=200, overlap=40, unit="words"):
    """
    Pack whole sentences into chunks of at most `chunk_size` units.
    Each new chunk starts with the last ~`overlap` units of the previous one.
    unit (Phase 3.1): "words" or "tokens" (the embedding model's tokens).
    """
    count = COUNTERS[unit]
    # 1. Break text into sentences, splitting any oversized ones by words.
    sentences = []
    for sentence in split_into_sentences(text):
        if count(sentence) > chunk_size:
            sentences.extend(split_long_sentence(sentence, chunk_size, count))
        else:
            sentences.append(sentence)

    chunks = []
    current = []        # sentences in the chunk we are currently filling
    current_words = 0   # how many words are in `current`

    for sentence in sentences:
        n_words = count(sentence)   # "words" in the names below = units (words or tokens)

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
                prev_words = count(prev)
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


def chunk_documents(documents, chunk_size=200, overlap=40, unit="words"):
    """
    Chunk every Document. Each chunk inherits its parent's metadata and gets
    a `chunk` number, so we can still cite "report.pdf, page 4, chunk 2".
    unit (Phase 3.1): "words" or "tokens".

    Small Documents (like one CSV row) fit in a single chunk and pass through
    unchanged apart from getting chunk = 1.
    """
    chunked = []
    for doc in documents:
        for i, piece in enumerate(chunk_text(doc.text, chunk_size, overlap, unit), start=1):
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
