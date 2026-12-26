"""
THE SESSION MEMORY FOR ANSWERS (a cache)
========================================

Asking the same question twice in one chat cost two or three Gemini calls each
time. Now each chat keeps its answers for some time, and the same question gets
the kept answer: no Gemini call and no search.

How long an answer stays:
  - KEEP_SECONDS after its LAST use (TTL, "time to live"). Each use starts the
    time again, so a question that is asked often stays.
  - at most MAX_ANSWERS for each chat. When it is full, the answer that was not
    used for the longest time goes out (LRU, "least recently used").
It is only in the server's memory (RAM), never on the disk. It is empty after
the chat is deleted, the server stops, or a document changes (an old answer
could then be wrong).

Only the SAME question is found (capitals, spaces and the last "?" do not
matter), never a similar one: "How many moons does Mars have?" and "... Venus
have?" are almost the same for an embedding model, and a wrong answer is much
worse than one more call.
"""

import re
import time
from collections import OrderedDict

from rag import config

KEEP_SECONDS = config.get("RAG_CACHE_MINUTES") * 60
MAX_ANSWERS = config.get("RAG_CACHE_ANSWERS")

# Words that point back to earlier messages. The same text can then mean
# something else later in the chat ("How many does it have?"), so it must be
# completed (rag/memory.py, one call) BEFORE it is looked up.
POINTS_BACK = re.compile(
    r"\b(it|its|they|them|their|theirs|he|him|his|she|her|hers|this|that|these|those|there|one|ones|same|"
    r"other|others|another|former|latter|above|previous|last|next|again|more|else|both)\b"
    r"|\bthe (document|file|pdf|paper|report|slides)s?\b"      # which one? The chat can move to another file
    r"|^(and|but|or|so|also|then|what about|how about|why|how|when|where|who|which one)\W*$"
    r"|^(and|but|or|so|also|then|what about|how about)\b", re.IGNORECASE)


def stands_alone(question):
    """True if the question means the same at every moment of the chat."""
    return not POINTS_BACK.search(question.strip())


def same_question(question):
    """The form in which two questions are compared."""
    return " ".join(question.lower().split()).rstrip(" ?!.")


class SessionAnswers:
    """The kept answers of ONE chat. clock: replaced in tests."""

    def __init__(self, keep_seconds=KEEP_SECONDS, max_answers=MAX_ANSWERS, clock=time.monotonic):
        self.keep_seconds, self.max_answers, self.clock = keep_seconds, max_answers, clock
        self.answers = OrderedDict()     # key -> (time of last use, value); the oldest use is first

    def __len__(self):
        return len(self.answers)

    @staticmethod
    def key(question, only=None):
        """only: the files chosen in "Search only in"; another choice can give another answer."""
        return same_question(question), tuple(sorted(only or ()))

    def drop_old(self):
        limit = self.clock() - self.keep_seconds
        while self.answers and next(iter(self.answers.values()))[0] <= limit:
            self.answers.popitem(last=False)

    def get(self, question, only=None):
        """The kept value, or None. A use starts its time again."""
        self.drop_old()
        key = self.key(question, only)
        if key not in self.answers:
            return None
        _, value = self.answers.pop(key)
        self.answers[key] = (self.clock(), value)      # back in, as the newest
        return value

    def put(self, question, only, value):
        key = self.key(question, only)
        self.answers.pop(key, None)
        self.answers[key] = (self.clock(), value)
        while len(self.answers) > self.max_answers:
            self.answers.popitem(last=False)

    def clear(self):
        self.answers.clear()
