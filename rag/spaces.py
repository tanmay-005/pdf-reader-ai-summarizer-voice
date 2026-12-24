"""
A SEPARATE SPACE FOR EACH USER (Phase 8.4)
==========================================

A space is everything that belongs to one user:

    users/<id>/docs/      the uploaded files
    users/<id>/index/     the search index of these files
    users/app.db          the chats (rag/chats.py)
    in memory             the tables (SQLite), and the last turns and kept answers of the chats

Why separate folders, and not one big index with a "user" field? With one
index, EVERY search must have the filter, and one forgotten filter shows the
files of somebody else. Here a question gets one Space, and there is no other
user's text in it. Nothing can leak by a forgotten line.

A question of user A does not wait for user B: each space has its own lock.
(The search models are shared; they have a small lock of their own.)

Only RAG_OPEN_SPACES spaces stay open in memory. The one that nobody used for
the longest time is closed; its files stay, and it opens again when needed.
"""

import shutil
import threading
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

from rag import chats, config, log, reader, users
from rag.evaluation import load_eval_documents
from rag.memory import Conversation
from rag.retriever import list_files
from rag.session_cache import SessionAnswers
from rag.table_qa import TableDB
from rag.vector_store import close_index, copy_index, sync_index

SAMPLES_FOLDER = "data"        # a new guest gets copies of the public sample files, to ask at once.
                               # Only the names in eval/documents.txt: data/ can have private files too


class Chat(Conversation):
    """One chat of the web page: the last turns (6.2) and its kept answers."""

    def __init__(self):
        super().__init__()
        self.kept = SessionAnswers()


class Space:
    """The files, index, tables and chats of one user. Only use them while holding `lock`."""

    def __init__(self, user_id, docs, index):
        self.user_id = user_id
        self.docs, self.index = Path(docs), Path(index)
        self.lock = threading.Lock()
        self.using = 0                         # requests that have this space now (Spaces.use)
        self.ready = False
        self.store = self.tables = None
        self.files = {}                        # {stored source: type}, as list_files()
        self.conversations = OrderedDict()     # conversation_id -> Chat

    def load(self):
        """Bring the index up to date with the folder, then the tables and the file list."""
        self.docs.mkdir(parents=True, exist_ok=True)
        # Files of visitors are read in a separate process, which can be stopped (rag/reader.py)
        load = None if self.user_id == users.OWNER.id else reader.READER.load
        self.store, report = sync_index(str(self.docs), str(self.index), load=load)
        self.tables = TableDB(str(self.docs))
        self.files = list_files(self.store)
        for chat in self.conversations.values():     # a document changed: kept answers may be wrong now
            chat.kept.clear()
        self.ready = True
        return report

    def conversation(self, conversation_id):
        """The conversation with this id. Not in memory (new, or the server started again): from the database."""
        for chat in self.conversations.values():     # empty the kept answers of chats nobody uses
            chat.kept.drop_old()
        if conversation_id not in self.conversations:
            conversation_id = conversation_id or uuid.uuid4().hex
            chat = self.conversations[conversation_id] = Chat()
            chat.restore(chats.turns(self.user_id, conversation_id, chat.turns.maxlen))
            while len(self.conversations) > config.get("RAG_MAX_CONVERSATIONS"):
                self.conversations.popitem(last=False)   # forget the oldest
        self.conversations.move_to_end(conversation_id)
        return conversation_id, self.conversations[conversation_id]


class Spaces:
    """All open spaces. `with spaces.use(user) as space:` is the only way to get one."""

    def __init__(self):
        self.lock = threading.Lock()           # only for the list below, never held during slow work
        self.open = OrderedDict()              # user id -> Space, the newest use last
        self.samples_lock = threading.Lock()

    @staticmethod
    def folder(user_id):
        return users.folder() / user_id

    def _new(self, user):
        if user == users.OWNER:                # accounts are off: the folders of the settings
            return Space(user.id, config.get("RAG_DATA_FOLDER"), config.get("RAG_DB_FOLDER"))
        return Space(user.id, self.folder(user.id) / "docs", self.folder(user.id) / "index")

    @contextmanager
    def use(self, user):
        """The space of this user, loaded. It stays open until the block ends."""
        with self.lock:
            space = self.open.get(user.id)
            if space is None:
                space = self.open[user.id] = self._new(user)
            self.open.move_to_end(user.id)
            space.using += 1
            self._close_some()
        try:
            with space.lock:
                if not space.ready:
                    space.load()
            yield space
        finally:
            with self.lock:
                space.using -= 1

    def forget_chats(self, user, chat_id=None):
        """The chat (None = all) was deleted from the database: also forget it in memory."""
        with self.lock:
            space = self.open.get(user.id)
        if space:
            with space.lock:
                for cid in [chat_id] if chat_id else list(space.conversations):
                    space.conversations.pop(cid, None)

    def _close_some(self):
        """Too many spaces in memory: close those that nobody uses now, the oldest first."""
        for user_id in list(self.open):
            if len(self.open) <= config.get("RAG_OPEN_SPACES"):
                return
            if self.open[user_id].using == 0:
                close_index(str(self.open.pop(user_id).index))

    # ---- guests

    def prepare_samples(self):
        """Index the sample files once, when the server starts. Every guest gets a copy of the result."""
        sync_index(SAMPLES_FOLDER, str(self.folder("_samples")), only=load_eval_documents())

    def fill_with_samples(self, user):
        """
        Copy the sample files and their index into a new user's space. Reading
        and indexing them takes many seconds (two of them need OCR); the copy
        takes less than one.
        """
        docs, index = self.folder(user.id) / "docs", self.folder(user.id) / "index"
        docs.mkdir(parents=True)
        for name in load_eval_documents():
            shutil.copyfile(Path(SAMPLES_FOLDER) / name, docs / name)
        with self.samples_lock:
            copy_index(str(self.folder("_samples")), str(docs), str(index))

    def move_guest(self, guest, account):
        """
        A guest signs in to an account that exists already: bring the guest's own
        files and chats, then delete the guest. A file of the account with the
        same name wins. The sample files do not come: perhaps the account deleted them.
        """
        samples = set(load_eval_documents())
        with self.use(account) as space, space.lock:
            new = [p for p in (self.folder(guest.id) / "docs").iterdir()
                   if p.name not in samples and not (space.docs / p.name).exists()]
            for path in new:
                shutil.copyfile(path, space.docs / path.name)
            if new:
                space.load()
        chats.copy_to(guest.id, account.id)
        self.delete(guest.id)

    def delete(self, user_id):
        """Delete a user: first the right to get in, then the files."""
        users.delete(user_id)
        self._remove_folder(user_id)

    def _remove_folder(self, user_id):
        with self.lock:
            space = self.open.get(user_id)
            if space and space.using:          # a question is still running: clean_up() comes again
                return False
            self.open.pop(user_id, None)
            index = str(self.folder(user_id) / "index")
            close_index(index, forget=True)
            shutil.rmtree(self.folder(user_id), ignore_errors=True)
        return not self.folder(user_id).exists()

    def clean_up(self):
        """Delete guests who did not come back, and folders whose user is gone. Returns how many folders."""
        for user_id in users.old_guests():
            users.delete(user_id)
        # First the folders, then the users: a guest who arrives in between is in the second list.
        folders = [p.name for p in users.folder().iterdir() if p.is_dir()]
        known = users.all_ids() | {"_samples"}
        gone = [name for name in folders if name not in known]
        removed = sum(self._remove_folder(name) for name in gone)
        if gone:
            log.event("clean_up", removed=removed, later=len(gone) - removed)
        return removed

    def close(self):
        with self.lock:
            for space in self.open.values():
                close_index(str(space.index))
            self.open.clear()
