"""
LIMITS FOR VISITORS (Phase 8.5)
===============================

The free Gemini key gives a fixed number of calls for each day, for ALL
visitors together. These limits stop one visitor from using everything:

  questions   for each user and day (a guest gets fewer)
  calls       for all users together and day, a little below Google's limit
  guests      new ones for each internet address and day, because a visitor can
              delete the cookie and be a new guest; and for all addresses together
  files       number, total size, and uploads for each day
  at once     one user can have only AT_ONCE requests that work

TAKE FIRST. A question is counted before it starts, in ONE SQL statement that
also checks the limit. With "look, then count later", 50 questions at the same
moment would all see a free place. A question that needed no Gemini call ("hi",
a kept answer) is given back.

A question normally needs up to 3 calls. A very long document needs one for each part,
so it counts as more than one question.

With RAG_ACCOUNTS=off nothing here is used: it is your computer and your key.
"""

import hashlib
import ipaddress
import shutil
import threading
from collections import Counter
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from rag import config, users

CALLS_OF_A_QUESTION = 3
AT_ONCE = 3
GOOGLE_TIME = ZoneInfo("America/Los_Angeles")      # Google's day starts at midnight there (13:30 in India in winter)
EVERYBODY = "all"

_lock = threading.Lock()
_working = Counter()          # user id -> requests that work now
_addresses = Counter()        # (day, address) -> new guests. Only in memory: we save no internet addresses


class LimitReached(Exception):
    """The text is for the user. what: one word for the log."""

    def __init__(self, what, text):
        super().__init__(text)
        self.what = what


def _google_now():
    return datetime.fromtimestamp(users._now(), GOOGLE_TIME)


def today():
    return _google_now().date().isoformat()


def hours_left():
    """Full hours until the new day, at least 1."""
    now = _google_now()
    midnight = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), GOOGLE_TIME)
    return max(1, round((midnight.astimezone(timezone.utc) - now.astimezone(timezone.utc)).total_seconds() / 3600))


def _again():
    hours = hours_left()
    return f"You can go on in about {hours} {'hour' if hours == 1 else 'hours'}."


# ---- the counters of a day, in users/app.db

def prepare(db):
    db.execute("CREATE TABLE IF NOT EXISTS usage (day TEXT NOT NULL, who TEXT NOT NULL, what TEXT NOT NULL, "
               "amount INTEGER NOT NULL, PRIMARY KEY (day, who, what))")
    db.execute("DELETE FROM usage WHERE day < ?", (today(),))


def take(who, what, limit):
    """Count one more, only if the limit allows it. True = it did."""
    with closing(users.connect()) as db, db:
        return db.execute("INSERT INTO usage VALUES (?1, ?2, ?3, 1) "
                          "ON CONFLICT DO UPDATE SET amount = amount + 1 WHERE amount < ?4",
                          (today(), who, what, limit)).rowcount == 1


def add(who, what, amount):
    """Count without a limit; a negative amount gives back."""
    with closing(users.connect()) as db, db:
        db.execute("INSERT INTO usage VALUES (?1, ?2, ?3, max(?4, 0)) "
                   "ON CONFLICT DO UPDATE SET amount = max(amount + ?4, 0)", (today(), who, what, amount))


def used(who, what):
    with closing(users.connect()) as db:
        row = db.execute("SELECT amount FROM usage WHERE day = ? AND who = ? AND what = ?",
                         (today(), who, what)).fetchone()
    return row[0] if row else 0


def _key(user):
    """
    Whose counter? For a Google account a hash of its number, not the user id:
    else "delete my account" and a new sign-in would start again at 0.
    """
    sub = users.sub_of(user.id) if user.kind == "google" else None
    return "g-" + hashlib.sha256(sub.encode()).hexdigest()[:32] if sub else user.id


# ---- questions

def question_limit(user):
    return config.get("RAG_GUEST_QUESTIONS") if user.kind == "guest" else config.get("RAG_USER_QUESTIONS")


def start_question(user):
    """Take a question of this user, or raise LimitReached."""
    if user == users.OWNER:
        return
    if used(EVERYBODY, "calls") >= config.get("RAG_DAY_CALLS"):
        raise LimitReached("calls", f"DocTalkie runs on a free plan, and all visitors together used it up for today. {_again()}")
    limit = question_limit(user)
    if not take(_key(user), "questions", limit):
        more = (" With a Google account you get more questions."
                if user.kind == "guest" and config.get("GOOGLE_CLIENT_ID") else "")
        raise LimitReached("questions", f"You used your {limit} questions for today. {_again()}{more}")


def end_question(user, calls):
    """calls: how many Gemini calls the question really needed."""
    if user == users.OWNER:
        return
    if calls:
        add(EVERYBODY, "calls", calls)
    questions = -(-calls // CALLS_OF_A_QUESTION)         # rounded up; 0 calls = 0 questions
    if questions != 1:
        add(_key(user), "questions", questions - 1)      # start_question() took one


@contextmanager
def at_once(user):
    """Without this, 100 requests of one user would keep all threads of the server busy."""
    if user == users.OWNER:
        yield
        return
    with _lock:
        if _working[user.id] >= AT_ONCE:
            raise LimitReached("at_once", "Your other questions or files are not ready yet. Wait a moment.")
        _working[user.id] += 1
    try:
        yield
    finally:
        with _lock:
            _working[user.id] -= 1
            if not _working[user.id]:
                del _working[user.id]


# ---- guests

def network(address):
    """One home has one IPv4 address, but a whole /64 block of IPv6 addresses."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return address
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return str(ip) if ip.version == 4 else str(ipaddress.ip_network((ip, 64), strict=False))


def start_guest(address):
    """A new guest from this internet address, or LimitReached."""
    _check_disk()
    key = (today(), network(address))
    with _lock:
        for old in [k for k in _addresses if k[0] != key[0]]:
            del _addresses[old]
        if _addresses[key] >= config.get("RAG_GUESTS_PER_ADDRESS"):
            raise LimitReached("guest_address", f"Too many new guests came from your internet address today. {_again()}")
        _addresses[key] += 1
    if not take(EVERYBODY, "guests", config.get("RAG_DAY_GUESTS")):
        raise LimitReached("guests", f"There were too many new guests today. {_again()}")


# ---- files

def _check_disk():
    free = shutil.disk_usage(users.folder()).free // 2**20
    if free < config.get("RAG_MIN_FREE_MB"):
        raise LimitReached("disk", "The server has no space for more files at the moment. Try again later.")


def files_of(space):
    """(number, bytes) of the files in this space."""
    sizes = [p.stat().st_size for p in space.docs.iterdir() if p.is_file()]
    return len(sizes), sum(sizes)


def start_upload(user, space, name, size):
    """May this user add this file? Else LimitReached. A new version of a file replaces the old one."""
    if user == users.OWNER:
        return
    _check_disk()
    number, total = files_of(space)
    old = space.docs / name
    if old.exists():
        number, total = number - 1, total - old.stat().st_size
    if number + 1 > config.get("RAG_USER_FILES"):
        raise LimitReached("files", f"You have {number} files, and that is the limit. Delete one first.")
    if total + size > config.get("RAG_USER_MB") * 2**20:
        raise LimitReached("files", f"Your files can have {config.get('RAG_USER_MB')} MB together. Delete one first.")
    if not take(_key(user), "uploads", config.get("RAG_USER_UPLOADS")):
        raise LimitReached("uploads", f"You added {config.get('RAG_USER_UPLOADS')} files today, and that is the limit. {_again()}")


def overview(user, space):
    """For the settings menu of the page."""
    number, total = files_of(space)
    return {"questions": {"used": used(_key(user), "questions"), "limit": question_limit(user)},
            "files": {"used": number, "limit": config.get("RAG_USER_FILES")},
            "mb": {"used": round(total / 2**20, 1), "limit": config.get("RAG_USER_MB")}, "hours_left": hours_left()}
