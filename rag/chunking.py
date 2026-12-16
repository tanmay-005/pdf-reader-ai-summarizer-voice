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

# The app's chunk settings, measured with python -m rag.eval_chunking.
# Phase 3.1: tokens 230/46 = about the same size as the old 200 words on
#   English prose, but never longer than the 254 tokens the model reads.
# Phase 3.2: headings + paragraphs. On a document whose sections only differ
#   by their heading: hit@4 92% -> 100%, heading questions at rank 1 4/15 -> 15/15.
# Phase 3.3 (python -m rag.eval_chunk_sizes): 230/46 STAYS. 100/20 found 2 more
#   paper facts in search, but Gemini's answers tied (81/82 correct each) and
#   230 gives Gemini about 50% more text around each fact. Over 254 tokens is
#   worse (the model cannot read the end); the overlap changed nothing.
# $env:RAG_CHUNK_UNIT="words" goes back to 200/40 words;
# $env:RAG_CHUNK_STRUCTURE="off" turns headings and paragraphs off.
def chunk_settings():
    """The chunk_documents options for the index (also stored in the index settings)."""
    if os.environ.get("RAG_CHUNK_UNIT", "tokens").lower() == "words":
        options = dict(unit="words", chunk_size=200, overlap=40)
    else:
        options = dict(unit="tokens", chunk_size=230, overlap=46)
    structure = os.environ.get("RAG_CHUNK_STRUCTURE", "on").lower() != "off"
    return {**options, "headings": structure, "paragraphs": structure}


def split_long_sentence(sentence, chunk_size, count=count_words, overlap=0):
    """Rare case: a single 'sentence' longer than chunk_size (e.g. a PDF table
    with no full stops). We have no choice but to cut it by words: add words
    until the next one would make the piece longer than chunk_size.
    Each piece starts with the last ~`overlap` units of the piece before it
    (Phase 3.2 fix: before, the pieces did not overlap at all, so a fact on a
    cut was split in two). A single word longer than a chunk is not split
    (MiniLM turns a word over 100 characters into one [UNK] token anyway)."""
    # The tokenizer works word by word, so a piece's size is the SUM of its
    # words' sizes: count each word once (fast, even for a very long sentence).
    words = sentence.split()
    sizes = [count(w) for w in words]
    pieces, current, current_size = [], [], 0      # current: indexes into words
    for i, size in enumerate(sizes):
        if current and current_size + size > chunk_size:
            pieces.append(" ".join(words[j] for j in current))
            carried, carried_size = [], 0           # the overlap: last words of the closed piece
            for j in reversed(current):
                if carried_size + sizes[j] > min(overlap, chunk_size - size):   # too much overlap, or no room
                    break
                carried.insert(0, j)
                carried_size += sizes[j]
            current, current_size = carried, carried_size
        current.append(i)
        current_size += size
    current = [words[j] for j in current]
    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_text(text, chunk_size=200, overlap=40, unit="words", paragraphs=False):
    """
    Pack whole sentences into chunks of at most `chunk_size` units.
    Each new chunk starts with the last ~`overlap` units of the previous one.
    unit (Phase 3.1): "words" or "tokens" (the embedding model's tokens).
    paragraphs (Phase 3.2): prefer to end a chunk where a paragraph ends. If
    the next paragraph does not fit and the chunk is already half full, the
    chunk is closed there (a clean break, no overlap needed), so one idea is
    not cut in two.
    """
    count = COUNTERS[unit]
    # 1. Break text into sentences, splitting any oversized ones by words.
    #    Each sentence remembers the size of the paragraph it STARTS (or None).
    blocks = re.split(r"\n\s*\n", text) if paragraphs else [text]
    sentences = []      # (sentence, size of the paragraph it starts, or None)
    for block in blocks:
        pieces = []
        for sentence in split_into_sentences(block):
            if count(sentence) > chunk_size:
                pieces.extend(split_long_sentence(sentence, chunk_size, count, overlap))
            else:
                pieces.append(sentence)
        size = sum(count(p) for p in pieces)
        sentences += [(p, size if j == 0 else None) for j, p in enumerate(pieces)]

    chunks = []
    current = []        # sentences in the chunk we are currently filling
    current_words = 0   # how many words are in `current`

    for sentence, paragraph_size in sentences:
        n_words = count(sentence)   # "words" in the names below = units (words or tokens)

        # Phase 3.2: a new paragraph that will not fit -> close the chunk here.
        if (paragraph_size is not None and current and current_words >= chunk_size // 2
                and current_words + paragraph_size > chunk_size):
            chunks.append(" ".join(current))
            current, current_words = [], 0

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


def chunk_documents(documents, chunk_size=200, overlap=40, unit="words", headings=False, paragraphs=False):
    """
    Chunk every Document. Each chunk inherits its parent's metadata and gets
    a `chunk` number, so we can still cite "report.pdf, page 4, chunk 2".
    unit (Phase 3.1): "words" or "tokens".
    headings (Phase 3.2): start EVERY chunk with the section's heading path
      ("Handbook > 2. Modules > 2.1 Greenhouse Module"). Before, only the first
      chunk of a section had its heading, so "Maximum occupancy is 3 people"
      in chunk 2 did not say WHICH module. The path counts towards chunk_size.
    paragraphs (Phase 3.2): see chunk_text.

    Small Documents (like one CSV row) fit in a single chunk and pass through
    unchanged apart from getting chunk = 1.
    """
    count = COUNTERS[unit]
    chunked = []
    for doc in documents:
        text, size = doc.text, chunk_size
        prefix = (doc.metadata.get("heading_path") or doc.metadata.get("section")) if headings else None
        if prefix:
            own = doc.metadata.get("section")
            if own and text.startswith(own):          # the path replaces the section's own heading line
                text = text[len(own):].lstrip()
            size = max(chunk_size - count(prefix), chunk_size // 2)
        for i, piece in enumerate(chunk_text(text, size, overlap, unit, paragraphs), start=1):
            chunked.append(Document(
                text=f"{prefix}\n{piece}" if prefix else piece,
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
