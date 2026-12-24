"""
PHASE 2.3: OCR (Optical Character Recognition)
==============================================

Goal: read text out of PICTURES: scanned PDF pages, photos, screenshots.

A scanned page has no text inside, only pixels, so pdfplumber finds nothing
and the page silently disappears from the index. OCR looks at the pixels and
works out the letters, in two stages:

    image --> 1. DETECT: where are the text lines? (boxes)
          --> 2. RECOGNISE: which characters are in each box? (+ a confidence score)

We use RapidOCR: pre-trained detection + recognition models that run with
onnxruntime on the CPU. The models ship inside the pip package, and it does
not need PyTorch (so it can't disturb our pinned CUDA torch install).

Each box comes back in the same shape as pdfplumber's words
(text, x0, x1, top, size), so the Phase 2.2 code that rebuilds lines, columns
and headings works on OCR output unchanged.
"""

import threading

import numpy as np

MIN_CONFIDENCE = 0.5   # drop boxes the model itself isn't sure about (usually specks or smudges)

_engine = None
_lock = threading.Lock()     # Phase 8.4: one image at a time


def get_engine():
    """Load the OCR models once, the first time they're needed (same idea as get_model in Step 3)."""
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR    # imported here: only OCR users pay the load time
        _engine = RapidOCR()
    return _engine


def ocr_image(image, scale=1.0):
    """
    Read the text in a PIL image.

    Returns (words, confidence):
      words       one dict per text box, like pdfplumber words:
                  {"text": "Asteroid Belt", "x0": 66, "x1": 204, "top": 75, "size": 19, "confidence": 0.99}
                  Positions are divided by `scale`, so a page rendered at 300 dpi
                  (scale 300/72) comes back in PDF points, like real PDF words.
      confidence  average confidence of the kept boxes (0-1), or None if nothing was read.
    """
    with _lock:
        result, _ = get_engine()(np.array(image.convert("RGB")))
    words = []
    for box, text, score in result or []:
        score = float(score)
        if score < MIN_CONFIDENCE or not text.strip():
            continue
        # box = 4 corner points: top-left, top-right, bottom-right, bottom-left.
        # On a tilted scan the box is tilted too.
        xs = [point[0] for point in box]
        ys = [point[1] for point in box]
        # Text height = length of the box's LEFT EDGE (top-left -> bottom-left).
        # Not max(y) - min(y): a long tilted line spans more vertical pixels
        # than a short heading, even when its letters are smaller.
        (tl_x, tl_y), (bl_x, bl_y) = box[0], box[3]
        height = float(np.hypot(bl_x - tl_x, bl_y - tl_y))
        width = max(xs) - min(xs)
        words.append({
            "text": text.strip(),
            "x0": min(xs) / scale, "x1": max(xs) / scale,
            "top": min(ys) / scale,
            "size": height / scale,               # used to group boxes into lines
            # Average width of one character: big/bold heading letters are much
            # wider. Measured on our scans: headings 1.6-2.1x the body, body
            # lines 0.9-1.2x. Box HEIGHT was unreliable for this (it depends
            # on letters like "l" and "p" and on padding).
            "char_width": width / len(text.strip()) / scale,
            "confidence": score,
        })
    confidence = sum(w["confidence"] for w in words) / len(words) if words else None
    return words, confidence
