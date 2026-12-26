"""
MONITORING: IS THE APP HEALTHY? (Phase 8.6)
===========================================

Two views of the same app:

  health()   for a machine. GET /health is public and says only "ok" or the
             name of the part that fails. An uptime service calls it every few
             minutes and sends an email when the status is not 200.
  stats()    for the admin: questions, failures, times and problems of the
             last days. GET /stats, the page /status, or  python -m rag.monitor

The numbers come from the log (rag/log.py), so there are no questions, file
names or email addresses in them.

"The server runs" is not the same as "the app works": if Gemini refuses every
question, the server is still up. So health() also looks at the last answers.
"""

import shutil
import threading
import time
from collections import Counter, deque
from contextlib import closing
from datetime import datetime, timedelta
from statistics import median

from rag import config, limits, log, users

DAYS = 14                       # the page shows so many
TIME_DAYS = 7                   # answer times are measured over so many
PROBLEMS = 20
KEEP_SECONDS = 20               # reading the log takes time: use the same result again so long
FAILED = ("error", "passages")  # no answer, or only the passages because Gemini failed
STREAK, STREAK_SECONDS = 5, 3600

_started = time.time()
_last = deque(maxlen=STREAK)    # (time, failed) of the last questions that needed Gemini
_lock = threading.Lock()
_kept = {}


# ---------------------------------------------------------------- health

def question_ended(outcome):
    """rag/api.py calls this after each question."""
    if outcome in FAILED or outcome in ("ok", "not_found"):
        _last.append((time.time(), outcome in FAILED))


def answers_fail():
    """True if the last STREAK questions all failed, and that was not long ago."""
    last = list(_last)
    return (len(last) == STREAK and all(failed for _, failed in last)
            and time.time() - last[-1][0] < STREAK_SECONDS)


def health():
    """{part: "ok" or "failing"}. Fast, because everybody can call it."""
    parts = {}
    try:
        with closing(users.connect()) as db:
            db.execute("SELECT count(*) FROM sessions").fetchone()
        parts["database"] = "ok"
    except Exception:                                 # sqlite3.Error, or no folder
        parts["database"] = "failing"
    try:
        free = shutil.disk_usage(users.folder()).free // 2**20
        parts["disk"] = "ok" if free >= config.get("RAG_MIN_FREE_MB") else "failing"
    except OSError:
        parts["disk"] = "failing"
    parts["answers"] = "failing" if answers_fail() else "ok"
    return parts


# ---------------------------------------------------------------- numbers

def day_of(event):
    """The day of Google (rag/limits.py), so that the numbers fit the daily limit."""
    return datetime.fromisoformat(event["time"]).astimezone(limits.GOOGLE_TIME).date().isoformat()


def slowest(seconds, share=0.95):
    """95% of the answers were as fast as this, or faster."""
    ordered = sorted(seconds)
    return ordered[min(len(ordered) - 1, int(len(ordered) * share))] if ordered else None


def count_days(events, days):
    """{day: Counter} and the answer times of each day. An event outside `days` is left out."""
    counts, times = {d: Counter() for d in days}, {d: [] for d in days}
    for e in events:
        day = day_of(e)
        if day not in counts:
            continue
        c, name = counts[day], e["event"]
        if name == "question":
            c["questions"] += 1
            c["calls"] += e.get("calls", 0)
            c["failed"] += e.get("outcome") in FAILED
            if e.get("outcome") in ("ok", "not_found"):          # a kept answer is always fast: it would hide a slow app
                times[day].append(e.get("seconds", 0))
        elif name in ("limit", "guest", "upload"):
            c[name] += 1
        elif name == "sign_in" and e.get("outcome") in ("new", "guest_became_user"):
            c["accounts"] += 1
    return counts, times


def problem_of(event):
    """The parts of a problem that the page shows."""
    return {"time": event["time"], "level": event["level"], "event": event["event"], "id": event.get("id", ""),
            "what": " ".join(str(event[k]) for k in ("error", "code", "status", "outcome", "why") if k in event),
            "where": event.get("where", "")}


def stats():
    """Everything for the status page. The same result for KEEP_SECONDS."""
    with _lock:
        if not _kept or time.monotonic() - _kept["at"] > KEEP_SECONDS:
            _kept.update(at=time.monotonic(), stats=_stats())
        return _kept["stats"]


def _stats():
    today = datetime.fromisoformat(limits.today()).date()
    days = [(today - timedelta(days=n)).isoformat() for n in range(DAYS - 1, -1, -1)]
    events = list(log.read_events())
    counts, times = count_days(events, days)
    recent = [s for d in days[-TIME_DAYS:] for s in times[d]]
    accounts = config.get("RAG_ACCOUNTS")
    with closing(users.connect()) as db:
        kinds = dict(db.execute("SELECT kind, count(*) FROM users GROUP BY kind"))
    names = ("questions", "failed", "limit", "calls", "guest", "accounts", "upload")
    return {
        "health": health(),
        "today": {**{n: counts[days[-1]][n] for n in names},
                  # The counter of the limit is exact, also if the log is off. The owner has only the log.
                  "calls": limits.used(limits.EVERYBODY, "calls") if accounts else counts[days[-1]]["calls"],
                  "calls_limit": config.get("RAG_DAY_CALLS") if accounts else None,
                  "hours_left": limits.hours_left()},
        "answer_seconds": {"typical": round(median(recent), 1) if recent else None, "slow": slowest(recent),
                           "answers": len(recent), "days": TIME_DAYS},
        "days": [{"day": d, **{n: counts[d][n] for n in names},
                  "seconds": round(median(times[d]), 1) if times[d] else None} for d in days],
        "problems": [problem_of(e) for e in events if e["level"] != "INFO"][-PROBLEMS:][::-1],
        "users": {"guests": kinds.get("guest", 0), "accounts": kinds.get("google", 0)} if accounts else None,
        "disk_free_mb": shutil.disk_usage(users.folder()).free // 2**20,
        "running_since": datetime.fromtimestamp(_started).astimezone().isoformat(timespec="seconds"),
        "log": config.get("RAG_LOG_FOLDER").lower() != "off",
    }


def main():
    """python -m rag.monitor: the same numbers in a terminal, for a server without a browser."""
    users.prepare()
    s = stats()
    t, a = s["today"], s["answer_seconds"]
    # The health of the ANSWERS is in the memory of the server, not here
    print("Database and disk:", ", ".join(f"{k} {v}" for k, v in s["health"].items() if k != "answers"))
    print(f"Today: {t['questions']} questions, {t['failed']} failed, {t['limit']} stopped by a limit, "
          f"{t['calls']}{' of ' + str(t['calls_limit']) if t['calls_limit'] else ''} Gemini calls")
    if a["answers"]:
        print(f"Answers of {a['days']} days: typical {a['typical']} s, slow {a['slow']} s ({a['answers']} answers)")
    for d in s["days"]:
        if d["questions"] or d["limit"]:
            print(f"  {d['day']}  questions {d['questions']:4}  failed {d['failed']:3}  limit {d['limit']:3}  calls {d['calls']:4}")
    print(f"Problems: {len(s['problems'])} (python -m rag.log shows them)")


if __name__ == "__main__":
    main()
