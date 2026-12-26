"""
ALL SETTINGS OF THE APP, IN ONE PLACE (Phase 8.1)
=================================================

Every value that can be different on another computer or server is in SETTINGS
below: folders, port, models, limits and switches. Before this step, 12 files
read the environment, each in its own way.

Where a value comes from (the first one that exists wins):
  1. the environment            $env:RAG_PORT="8001"
  2. the .env file              RAG_PORT=8001
  3. the default in SETTINGS

So the same code runs on a laptop and on a server: only the environment is
different. An empty value ("RAG_PORT=") means "use the default".

The secret key is a setting too, but it is never printed.

What is NOT here: numbers that our tests chose, for example TOP_K, MIN_SCORE
or the chunk size. They are part of the method. To change one needs a new
test, not a new server.

    python -m rag.config          show every setting, its value and its source
"""

import os
from pathlib import Path
from typing import NamedTuple

from dotenv import load_dotenv

# This must run before any other module reads a setting. Every module imports
# this file, so it does. (Before: generator.py did it, AFTER embeddings.py had
# already chosen its model, and RAG_EMBED_MODEL in .env was ignored.)
_in_environment = set(os.environ)            # to show where a value comes from
load_dotenv(Path(__file__).resolve().parent.parent / ".env")   # never replaces a value of the environment


class Setting(NamedTuple):
    default: object              # its type is the type of the setting (True/False = on/off)
    help: str
    choices: tuple = ()
    low: int = 1                 # numbers: the smallest and the biggest value
    high: int = 10**9
    secret: bool = False


SETTINGS = {
    # --- Gemini ---
    "GEMINI_API_KEY": Setting("", "your key from aistudio.google.com", secret=True),
    "GEMINI_MODEL": Setting("gemini-3.5-flash-lite", "the model that answers"),
    "GEMINI_FALLBACK_MODEL": Setting("gemini-3.8-flash", "used when the daily limit is reached (off = none)"),
    "GEMINI_REWRITE_MODEL": Setting("gemini-3.5-flash-lite", "the model for RAG_REWRITE"),
    # --- folders and server ---
    "RAG_DATA_FOLDER": Setting("data", "the documents"),
    "RAG_DB_FOLDER": Setting("vector_db", "the search index"),
    "RAG_LOG_FOLDER": Setting("logs", "the log files (off = only the screen)"),
    "RAG_HOST": Setting("127.0.0.1", "127.0.0.1 = only this computer; 0.0.0.0 = the network too"),
    "RAG_PORT": Setting(8000, "the port of the web page", high=65535),
    # --- users ---
    "RAG_ACCOUNTS": Setting(False, "each visitor has their own documents (off = one user, your own computer)"),
    "RAG_USERS_FOLDER": Setting("users", "the database (users and chats) and, with accounts, the files of each user"),
    "GOOGLE_CLIENT_ID": Setting("", "for \"Sign in with Google\" (empty = only guests); console.cloud.google.com"),
    "GOOGLE_CLIENT_SECRET": Setting("", "the secret that belongs to it", secret=True),
    "RAG_PUBLIC_URL": Setting("", "the address that visitors type (empty = http://127.0.0.1 and the port)"),
    "RAG_ADMIN_EMAIL": Setting("", "the Google account that may open /status (empty = nobody)"),
    "RAG_GUEST_HOURS": Setting(24, "a guest who does not come back for this time is deleted, with all files"),
    "RAG_OPEN_SPACES": Setting(50, "users whose index stays open in memory"),
    # --- limits for visitors (only with accounts; rag/limits.py) ---
    "RAG_GUEST_QUESTIONS": Setting(15, "questions of one guest for each day"),
    "RAG_USER_QUESTIONS": Setting(40, "questions of one user with a Google account for each day"),
    "RAG_DAY_CALLS": Setting(450, "Gemini calls of all users together for each day (the free limit is 500)"),
    "RAG_GUESTS_PER_ADDRESS": Setting(5, "new guests from one internet address for each day"),
    "RAG_DAY_GUESTS": Setting(200, "new guests for each day, all together"),
    "RAG_USER_FILES": Setting(30, "files of one user (11 are the sample files)", low=12),
    "RAG_USER_MB": Setting(50, "size of all files of one user"),
    "RAG_USER_UPLOADS": Setting(30, "uploads of one user for each day"),
    "RAG_FILE_SECONDS": Setting(120, "longest time to read one file", low=5),
    "RAG_MIN_FREE_MB": Setting(1000, "no new files or guests if the disk has less space"),
    # --- limits ---
    "RAG_MAX_UPLOAD_MB": Setting(20, "biggest file that can be uploaded", high=1000),
    "RAG_MAX_QUESTION_CHARS": Setting(2000, "longest question"),
    "RAG_MAX_CONVERSATIONS": Setting(200, "chats the server remembers"),
    "RAG_CACHE_MINUTES": Setting(60, "how long a chat keeps an answer after its last use"),
    "RAG_CACHE_ANSWERS": Setting(50, "answers kept for each chat"),
    "RAG_GEMINI_SECONDS": Setting(60, "time one question may lose with failed tries and waits for Gemini", low=10),
    "RAG_DOC_TOKENS": Setting(60000, "up to this size a whole document is read in one call"),
    # --- database and models ---
    "RAG_VECTOR_DB": Setting("qdrant", "the vector database", ("qdrant", "chroma", "numpy")),
    "QDRANT_URL": Setting("", "address of a Qdrant server (empty = a local folder)"),
    "QDRANT_API_KEY": Setting("", "key of the Qdrant server", secret=True),
    "RAG_EMBED_MODEL": Setting("minilm", "the embedding model", ("minilm", "bge-small", "bge-base")),
    # --- parts of the pipeline (to compare them) ---
    "RAG_SEARCH": Setting("hybrid", "meaning and keywords, or meaning only", ("hybrid", "dense")),
    "RAG_FUSION": Setting("dbsf", "how the two result lists are joined", ("dbsf", "rrf")),
    "RAG_RERANK": Setting(True, "the cross-encoder sorts the results again"),
    "RAG_REWRITE": Setting(False, "Gemini writes more search queries"),
    "RAG_ROUTING": Setting(True, "choose between search, tables and whole documents"),
    "RAG_MEMORY": Setting(True, "follow-up questions"),
    "RAG_STREAM": Setting(True, "show the answer while it is written"),
    "RAG_GUARDRAILS": Setting(True, "checks against tricks in questions and documents"),
    "RAG_GENERAL_KNOWLEDGE": Setting(False, "answers from outside the documents, with a label"),
    "RAG_CHUNK_UNIT": Setting("tokens", "how the chunk size is counted", ("tokens", "words")),
    "RAG_CHUNK_STRUCTURE": Setting(True, "cut at headings and paragraphs"),
}


class ConfigError(ValueError):
    """A setting has a value that cannot be used."""


def get(name):
    """
    The value of a setting, with the right type. It is read at each call, not
    once at the start: the evaluations change a setting while they run.
    """
    setting = SETTINGS[name]
    text = os.environ.get(name, "").strip()
    if not text:
        return setting.default
    if isinstance(setting.default, bool):        # before int: in Python, True is also an int
        if text.lower() not in ("on", "off"):
            raise ConfigError(f"{name} must be on or off, not {text!r}")
        return text.lower() == "on"
    if isinstance(setting.default, int):
        try:
            number = int(text)
        except ValueError:
            raise ConfigError(f"{name} must be a whole number, not {text!r}") from None
        if not setting.low <= number <= setting.high:
            raise ConfigError(f"{name} must be from {setting.low} to {setting.high}, not {number}")
        return number
    if setting.choices:
        if text.lower() not in setting.choices:
            raise ConfigError(f"{name} must be one of {', '.join(setting.choices)}, not {text!r}")
        return text.lower()
    return text


def without_secrets():
    """The environment for another process that must not know the keys (rag/reader.py).
    Empty, and not missing: else that process would take them from .env."""
    return {**os.environ, **{name: "" for name, setting in SETTINGS.items() if setting.secret}}


def check():
    """
    Look at ALL settings when the server starts, and report every mistake at
    once. Without this, a wrong value is found much later, by a user.
    """
    mistakes = []
    for name in SETTINGS:
        try:
            get(name)
        except ConfigError as e:
            mistakes.append(str(e))
    # A name with a spelling mistake (RAG_PROT) would do nothing, and nobody would see it.
    mistakes += [f"{name} is not a setting of this app (a spelling mistake?)"
                 for name in sorted(os.environ) if name.startswith("RAG_") and name not in SETTINGS]
    if not mistakes and get("RAG_ACCOUNTS") and get("RAG_REWRITE"):
        mistakes.append("RAG_REWRITE cannot be on with RAG_ACCOUNTS: it keeps the questions of all users in one file")
    if not mistakes:
        if bool(get("GOOGLE_CLIENT_ID")) != bool(get("GOOGLE_CLIENT_SECRET")):
            mistakes.append("GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET belong together: set both, or none")
        url = get("RAG_PUBLIC_URL")
        if url and not url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
            mistakes.append("RAG_PUBLIC_URL must start with https:// (http:// only for 127.0.0.1 and localhost)")
    if mistakes:
        raise ConfigError("Wrong settings:\n  - " + "\n  - ".join(mistakes))


def stop_if_wrong():
    """The first thing the app does: end with the clear message, not a traceback."""
    try:
        check()
    except ConfigError as e:
        raise SystemExit(str(e)) from None


def show():
    """Print the settings. A secret shows only if it is there, never its value."""
    for name, setting in SETTINGS.items():
        source = ("default" if not os.environ.get(name, "").strip()
                  else "environment" if name in _in_environment else ".env")
        try:
            value = get(name)
        except ConfigError as e:
            value = f"WRONG: {e}" if not setting.secret else "WRONG"
        if setting.secret:
            value = "(set)" if value else "(not set)"
        elif isinstance(value, bool):
            value = "on" if value else "off"
        print(f"{name:24} {str(value) or '(empty)':24} {source:12} {setting.help}")


if __name__ == "__main__":
    show()
    stop_if_wrong()
