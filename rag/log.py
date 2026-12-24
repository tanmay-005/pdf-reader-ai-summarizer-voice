"""
THE LOG: WHAT HAPPENED, WITHOUT PRIVATE TEXT (Phase 8.2)
========================================================

On a server nobody looks at the screen. When a user says "it did not work",
the log must answer: when, which part, how long, which error.

Each event is ONE LINE OF JSON in logs/app.log, so a program can read it:

  {"time": "2026-12-25T14:03:11+05:30", "level": "INFO", "event": "question",
   "id": "3f9a1c20", "outcome": "ok", "route": "search", "seconds": 3.2, "calls": 2}

All lines of one request have the same id. When a question fails, the user
sees this number, and we can find it:

    python -m rag.log                the last problems
    python -m rag.log 3f9a1c20       everything about one request

NEVER in the log: questions, answers, document text, SQL, file names, keys.
A name such as "blood_test_result.pdf" is private too. The message of an error can
hold such text ("invalid input: ..."), so we write the error's TYPE and the
place in our code. Only the messages of Google about limits and busy servers
are kept.

The file cannot fill the disk: at 5 MB a new one starts, and 5 old ones stay.
"""

import contextvars
import json
import logging
import sys
import traceback
import uuid
from contextlib import contextmanager
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from rag import config

FILE_NAME = "app.log"
MAX_BYTES, OLD_FILES = 5_000_000, 5
SAFE_MESSAGE_CODES = (401, 403, 429, 500, 503, 504)    # Google's own texts; a 400 can quote our input

# Every Gemini call goes through these, so they say nothing about the place of an error.
WRAPPERS = ("with_retries", "with_fallback", "_started", "<lambda>", "generate_content", "generate_content_stream")

_request = contextvars.ContextVar("request", default=None)   # the facts of the request that runs now


# ------------------------------------------------------------------ writing

class JsonLine(logging.Formatter):
    def format(self, record):
        when = datetime.fromtimestamp(record.created).astimezone().isoformat(timespec="seconds")
        return json.dumps({"time": when, "level": record.levelname, "event": record.msg, **record.fields},
                          ensure_ascii=False, default=str)


class ScreenLine(logging.Formatter):
    def format(self, record):
        facts = " ".join(f"{k}={v}" for k, v in record.fields.items())
        return f"{datetime.fromtimestamp(record.created):%H:%M:%S} {record.text or record.msg} {facts}".rstrip()


class Screen(logging.StreamHandler):
    """Always the CURRENT sys.stdout (a test or a notebook can replace it)."""
    stream = property(lambda self: sys.stdout, lambda self, value: None)


logger = logging.getLogger("doctalkie")
logger.propagate = False
logger.setLevel(logging.INFO)
_screen = Screen()
_screen.setFormatter(ScreenLine())
_screen.setLevel(logging.WARNING)      # the terminal app and the evaluations: only problems
logger.addHandler(_screen)


def start():
    """The server calls this once: also the normal events, and also in the file."""
    _screen.setLevel(logging.INFO)
    # uvicorn's own line for each request shows the file name (DELETE /files/my_file.pdf)
    logging.getLogger("uvicorn.access").disabled = True
    folder = config.get("RAG_LOG_FOLDER")
    if folder.lower() == "off" or any(isinstance(h, RotatingFileHandler) for h in logger.handlers):
        return
    Path(folder).mkdir(parents=True, exist_ok=True)
    file = RotatingFileHandler(Path(folder) / FILE_NAME, maxBytes=MAX_BYTES, backupCount=OLD_FILES, encoding="utf-8")
    file.setFormatter(JsonLine())
    logger.addHandler(file)


def event(name, text="", level=logging.INFO, **fields):
    """Write one event. text: a sentence for the screen only."""
    current = _request.get()
    if current:
        fields = {"id": current["id"], **fields}
    logger.log(level, name, extra={"fields": fields, "text": text})


def describe(error):
    """The facts of an error that are safe to write."""
    facts = {"error": type(error).__name__}
    code = getattr(error, "code", None)
    if isinstance(code, int):                       # an error from Gemini
        facts["code"] = code
        if code in SAFE_MESSAGE_CODES:
            facts["message"] = " ".join(str(getattr(error, "message", "") or "").split())[:300]
    here = Path(__file__).parent
    places = [f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in traceback.extract_tb(error.__traceback__)
              if Path(f.filename).parent == here and f.name not in WRAPPERS]
    if places:
        facts["where"] = " > ".join(places[-3:])    # file, line and function, never the values
    return facts


def problem(name, error, level=None, **fields):
    """Write an error. WARNING: something outside failed (Gemini, the internet, a
    damaged file) and the app went on another way. ERROR: the user got no
    answer, or the fault is in our own code (a KeyError must not look like a busy server)."""
    if level is None:
        outside = isinstance(getattr(error, "code", None), int) or type(error).__module__.startswith("httpx")
        level = logging.WARNING if outside else logging.ERROR
    event(name, level=level, **fields, **describe(error))


# ------------------------------------------------------------------ one request

@contextmanager
def request():
    """All events inside get the same id. Gives a dict to collect facts in."""
    outer = _request.get()
    facts = {"id": outer["id"] if outer else uuid.uuid4().hex[:8]}
    token = _request.set(facts)
    try:
        yield facts
    finally:
        _request.reset(token)


def note(**facts):
    """Add facts to the line of the current request (nothing happens outside a request)."""
    current = _request.get()
    if current is not None:
        current.update(facts)


def count(**amounts):
    """Add amounts to the counters of the current request: count(calls=1)."""
    current = _request.get()
    if current is not None:
        for name, amount in amounts.items():
            current[name] = round(current.get(name, 0) + amount, 2)


# ------------------------------------------------------------------ reading

def read_events(folder=None):
    """Every event in the log files, the oldest first."""
    base = Path(folder or config.get("RAG_LOG_FOLDER")) / FILE_NAME
    for path in [Path(f"{base}.{n}") for n in range(OLD_FILES, 0, -1)] + [base]:
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:        # the computer stopped in the middle of a line
                    continue


def main():
    wanted = sys.argv[1] if len(sys.argv) > 1 else None
    events = [e for e in read_events() if (e.get("id") == wanted if wanted else e["level"] != "INFO")]
    for e in events if wanted else events[-20:]:
        head = f"{e.pop('time')[:19].replace('T', ' ')}  {e.pop('level'):7}  {e.pop('event')}"
        print(head + "  " + " ".join(f"{k}={v}" for k, v in e.items()))
    if not events:
        print(f"Nothing in the log for {wanted}." if wanted else "No problems in the log.")


if __name__ == "__main__":
    main()
