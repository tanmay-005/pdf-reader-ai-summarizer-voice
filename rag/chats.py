"""
THE CHATS OF EACH USER, IN A DATABASE (Phase 8.4, part 2)
=========================================================

Before, the page kept its chats in the browser. Another browser, or a cleaned
one, had nothing. Now the server saves them, in the same SQLite file as the
users (users/app.db):

    chats      one line for each chat: the user, the title
    messages   one line for each question: the text, and the answer as JSON

  1. start()  saves the question BEFORE Gemini is asked.
  2. finish() saves the answer, the error, or the part before Stop.

Every function needs the user's id, and every SQL statement has it in WHERE.
The id of a chat comes from the browser, so it proves nothing: user B can send
the id of a chat of user A, and gets (or makes) only a chat of user B.

If the user is deleted, the database deletes the chats too (ON DELETE CASCADE).
"""

import json
import sqlite3
import uuid
from contextlib import closing

from rag import users

MAX_TITLE = 80


def prepare(db):
    """Make the tables; called by users.prepare()."""
    db.execute("CREATE TABLE IF NOT EXISTS chats (user_id TEXT NOT NULL REFERENCES users (id) ON DELETE CASCADE, "
               "id TEXT NOT NULL, title TEXT NOT NULL, PRIMARY KEY (user_id, id))")
    db.execute("CREATE TABLE IF NOT EXISTS messages (user_id TEXT NOT NULL, chat_id TEXT NOT NULL, id TEXT NOT NULL, "
               "question TEXT NOT NULL, only_files TEXT, answer TEXT, error TEXT, "
               "complete TEXT, attempt TEXT, PRIMARY KEY (user_id, chat_id, id), "
               "FOREIGN KEY (user_id, chat_id) REFERENCES chats (user_id, id) ON DELETE CASCADE)")


def start(user_id, chat_id, message_id, question, only=None, title=None):
    """
    Save the question. Returns the number of this try, for finish(). The same
    message again ("Ask again") keeps its place in the chat and loses its old answer.
    """
    attempt = uuid.uuid4().hex
    with closing(users.connect()) as db, db:
        # A new title comes with the first real question. Without one, the old title stays.
        db.execute("INSERT INTO chats VALUES (?1, ?2, coalesce(?3, ?4)) "
                   "ON CONFLICT DO UPDATE SET title = coalesce(?3, title)",
                   (user_id, chat_id, title and title[:MAX_TITLE], question[:MAX_TITLE]))
        db.execute("INSERT INTO messages (user_id, chat_id, id, question, only_files, attempt) VALUES (?, ?, ?, ?, ?, ?) "
                   "ON CONFLICT DO UPDATE SET question = excluded.question, only_files = excluded.only_files, "
                   "attempt = excluded.attempt, answer = NULL, error = NULL, complete = NULL",
                   (user_id, chat_id, message_id, question, json.dumps(only) if only else None, attempt))
    return attempt


def finish(attempt, answer=None, error=None, complete=None):
    """
    Save how the try ended. It only UPDATES: if the chat was deleted, or a newer
    try has started, there is no such line and nothing happens.
    complete: the question with its context ("How big is Mars?"), for turns().
    """
    with closing(users.connect()) as db, db:
        db.execute("UPDATE messages SET answer = ?, error = ?, complete = ? WHERE attempt = ?",
                   (json.dumps(answer, ensure_ascii=False) if answer else None, error, complete, attempt))


def all_of(user_id):
    """All chats of the user as the page needs them, the newest chat first."""
    with closing(users.connect()) as db:
        chats = {cid: {"id": cid, "title": title, "msgs": []} for cid, title in db.execute(
            "SELECT id, title FROM chats WHERE user_id = ? ORDER BY rowid DESC", (user_id,))}
        for cid, mid, question, only, answer, error in db.execute(
                "SELECT chat_id, id, question, only_files, answer, error FROM messages WHERE user_id = ? ORDER BY rowid",
                (user_id,)):
            if cid in chats:             # a chat made between the two queries: next time
                chats[cid]["msgs"].append({"id": mid, "q": question, "only": json.loads(only) if only else [],
                                           "a": json.loads(answer) if answer else None, "error": error})
    return list(chats.values())


def turns(user_id, chat_id, count):
    """The last answered questions of a chat, to give it its memory back: [(complete question, answer, places)]."""
    with closing(users.connect()) as db:
        rows = db.execute("SELECT complete, answer FROM messages WHERE user_id = ? AND chat_id = ? "
                          "AND complete IS NOT NULL ORDER BY rowid DESC LIMIT ?", (user_id, chat_id, count)).fetchall()
    answers = [(question, json.loads(answer)) for question, answer in reversed(rows)]
    return [(question, a["answer"], [s["source"] for s in a["sources"]]) for question, a in answers]


def rename(user_id, chat_id, title):
    with closing(users.connect()) as db, db:
        return db.execute("UPDATE chats SET title = ? WHERE user_id = ? AND id = ?",
                          (title[:MAX_TITLE], user_id, chat_id)).rowcount == 1


def delete(user_id, chat_id=None):
    """Delete one chat, or all chats of the user."""
    with closing(users.connect()) as db, db:
        return db.execute("DELETE FROM chats WHERE user_id = ?1 AND (?2 IS NULL OR id = ?2)",
                          (user_id, chat_id)).rowcount


def copy_to(from_user, to_user):
    """A guest signs in to an account that exists already: the chats go with them."""
    with closing(users.connect()) as db, db:
        db.execute("INSERT OR IGNORE INTO chats SELECT ?, id, title FROM chats WHERE user_id = ? ORDER BY rowid",
                   (to_user, from_user))
        db.execute("INSERT OR IGNORE INTO messages SELECT ?, chat_id, id, question, only_files, answer, error, "
                   "complete, attempt FROM messages WHERE user_id = ? ORDER BY rowid", (to_user, from_user))


def bring_in(user_id, old):
    """Save chats that an older version kept in the browser. A chat that is already here is not changed."""
    with closing(users.connect()) as db, db:
        for chat in reversed(old):       # the page has the newest first
            try:
                db.execute("INSERT INTO chats VALUES (?, ?, ?)", (user_id, chat["id"], chat["title"][:MAX_TITLE]))
            except sqlite3.IntegrityError:
                continue
            db.executemany("INSERT OR IGNORE INTO messages (user_id, chat_id, id, question, only_files, answer, error) "
                           "VALUES (?, ?, ?, ?, ?, ?, ?)",
                           [(user_id, chat["id"], m["id"], m["q"], json.dumps(m["only"]) if m["only"] else None,
                             json.dumps(m["a"], ensure_ascii=False) if m["a"] else None, m["error"])
                            for m in chat["msgs"]])
