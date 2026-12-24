"""
WHO IS IT? USERS AND SESSIONS (Phase 8.4)
=========================================

With RAG_ACCOUNTS=on, every request must belong to a user. A small SQLite
database (users/app.db) knows the users and their sessions.

How the browser proves who it is:
  1. "Try as guest" or "Sign in with Google" makes a user and a TOKEN: 32 random bytes, impossible to guess.
  2. The browser keeps the token in a cookie and sends it with every request.
     HttpOnly: no script on the page can read it. SameSite=Lax: another site
     cannot use it to send requests in the user's name.
  3. The database has only the SHA-256 HASH of the token. Somebody who steals
     the database cannot use it to get in.

A guest who was away for RAG_GUEST_HOURS is deleted, with all files
(rag/spaces.py does the files).

With RAG_ACCOUNTS=off (your own computer) there is one user, the OWNER, with
the folder data/, exactly as before.
"""

import hashlib
import secrets
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

from rag import config

_now = time.time              # the tests replace it
SESSION_DAYS = 30             # then a person with a Google account signs in again
LOGIN_SECONDS = 600           # so long may the trip to Google and back take
SEEN_EVERY = 60               # seconds; "last seen" is not written more often than this


class User(NamedTuple):
    id: str                   # 32 random letters and digits; also the name of the user's folder
    kind: str                 # "owner", "guest" or "google"
    name: str                 # what the page shows; for "google" the email address


OWNER = User("owner", "owner", "")


def folder():
    return Path(config.get("RAG_USERS_FOLDER"))


def connect():
    """A new connection for each use: SQLite connections must not be shared by threads."""
    folder().mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(folder() / "app.db", timeout=10)
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("PRAGMA secure_delete = ON")          # deleted text is overwritten, not only marked as free
    return db


def prepare():
    """Make the tables (once, when the server starts)."""
    from rag import chats, limits                     # imported here: they import users
    with closing(connect()) as db, db:
        db.execute("PRAGMA journal_mode = WAL")       # reading and writing at the same time
        db.execute("CREATE TABLE IF NOT EXISTS users (id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, "
                   "created REAL NOT NULL, seen REAL NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS sessions (token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL "
                   "REFERENCES users (id) ON DELETE CASCADE, created REAL NOT NULL)")
        # sub: Google's number for this person (rag/google_login.py)
        db.execute("CREATE TABLE IF NOT EXISTS google_accounts (sub TEXT PRIMARY KEY, user_id TEXT NOT NULL UNIQUE "
                   "REFERENCES users (id) ON DELETE CASCADE)")
        # Sign-ins that are at Google now
        db.execute("CREATE TABLE IF NOT EXISTS logins (state_hash TEXT PRIMARY KEY, nonce TEXT NOT NULL, "
                   "verifier TEXT NOT NULL, created REAL NOT NULL)")
        # The owner has no session: nobody can get in as the owner when accounts are on.
        db.execute("INSERT OR IGNORE INTO users VALUES (?, ?, ?, ?, ?)", (*OWNER, _now(), _now()))
        chats.prepare(db)
        limits.prepare(db)


def _hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def new_guest():
    """(user, token). The token goes to the browser and is saved nowhere."""
    user, token, now = User(uuid.uuid4().hex, "guest", "Guest"), secrets.token_urlsafe(32), _now()
    with closing(connect()) as db, db:
        db.execute("INSERT INTO users VALUES (?, ?, ?, ?, ?)", (*user, now, now))
        db.execute("INSERT INTO sessions VALUES (?, ?, ?)", (_hash(token), user.id, now))
    return user, token


def user_of(token):
    """The user of this token, or None (unknown, signed out, or a guest whose time is over)."""
    if not token:
        return None
    now = _now()
    with closing(connect()) as db, db:
        row = db.execute("SELECT u.id, u.kind, u.name, u.seen, s.created FROM sessions s JOIN users u ON u.id = s.user_id "
                         "WHERE s.token_hash = ?", (_hash(token),)).fetchone()
        if row is None or (row[1] == "guest" and row[3] <= _guest_limit()):
            return None
        if row[1] == "google" and now - row[4] > SESSION_DAYS * 24 * 3600:
            return None
        if now - row[3] > SEEN_EVERY:
            db.execute("UPDATE users SET seen = ? WHERE id = ?", (now, row[0]))
    return User(*row[:3])


def new_session(user_id):
    """A token for a new session of this user."""
    token = secrets.token_urlsafe(32)
    with closing(connect()) as db, db:
        db.execute("INSERT INTO sessions VALUES (?, ?, ?)", (_hash(token), user_id, _now()))
    return token


def end_session(token):
    """Sign out: the token opens nothing from now on, also if somebody has a copy."""
    with closing(connect()) as db, db:
        db.execute("DELETE FROM sessions WHERE token_hash = ?", (_hash(token or ""),))


# ---- Google accounts

def google_user(person):
    """The user of this Google account, or None. The email can have changed: save the new one."""
    with closing(connect()) as db, db:
        row = db.execute("SELECT user_id FROM google_accounts WHERE sub = ?", (person.sub,)).fetchone()
        if row is None:
            return None
        db.execute("UPDATE users SET name = ?, seen = ? WHERE id = ?", (person.email, _now(), row[0]))
    return User(row[0], "google", person.email)


def sub_of(user_id):
    """Google's number for this user, or None."""
    with closing(connect()) as db:
        row = db.execute("SELECT sub FROM google_accounts WHERE user_id = ?", (user_id,)).fetchone()
    return row[0] if row else None


def new_google_user(person):
    """A new user for this Google account. IntegrityError: the account exists already."""
    user, now = User(uuid.uuid4().hex, "google", person.email), _now()
    with closing(connect()) as db, db:
        db.execute("INSERT INTO users VALUES (?, ?, ?, ?, ?)", (*user, now, now))
        db.execute("INSERT INTO google_accounts VALUES (?, ?)", (person.sub, user.id))
    return user


def guest_to_google(guest, person):
    """The guest signs in for the first time: the same user, files and chats, but now never deleted by time."""
    with closing(connect()) as db, db:
        db.execute("INSERT INTO google_accounts VALUES (?, ?)", (person.sub, guest.id))
        db.execute("UPDATE users SET kind = 'google', name = ? WHERE id = ?", (person.email, guest.id))
    return User(guest.id, "google", person.email)


def save_login(state, nonce, verifier):
    with closing(connect()) as db, db:
        db.execute("DELETE FROM logins WHERE created <= ?", (_now() - LOGIN_SECONDS,))
        db.execute("INSERT INTO logins VALUES (?, ?, ?, ?)", (_hash(state), nonce, verifier, _now()))


def take_login(state):
    """(nonce, verifier) of this sign-in, once; None if unknown or too old."""
    with closing(connect()) as db, db:
        rows = db.execute("DELETE FROM logins WHERE state_hash = ? RETURNING nonce, verifier, created",
                          (_hash(state),)).fetchall()
    return rows[0][:2] if rows and rows[0][2] > _now() - LOGIN_SECONDS else None


def _guest_limit():
    return _now() - config.get("RAG_GUEST_HOURS") * 3600


def old_guests():
    """The ids of the guests whose time is over."""
    with closing(connect()) as db:
        return [r[0] for r in db.execute("SELECT id FROM users WHERE kind = 'guest' AND seen <= ?", (_guest_limit(),))]


def delete(user_id):
    """Delete the user and the sessions (ON DELETE CASCADE). From now on the token opens nothing."""
    with closing(connect()) as db, db:
        db.execute("DELETE FROM users WHERE id = ?", (user_id,))


def all_ids():
    with closing(connect()) as db:
        return {r[0] for r in db.execute("SELECT id FROM users")}
