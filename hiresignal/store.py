"""Local SQLite store: everything the dashboard shows lives in private/hiresignal.db on your Mac."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import date, datetime, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  job TEXT NOT NULL,              -- Job fields as JSON
  status TEXT NOT NULL,           -- found | needs_info | review | applied | skipped | closed
  ai_score REAL DEFAULT 0,        -- 0-100, the AI's "apply?" score
  ai_reasons TEXT DEFAULT '[]',
  fit REAL DEFAULT 0,             -- 0-100 skill match
  tier INTEGER DEFAULT 0,
  fraud_level TEXT DEFAULT '',
  docs TEXT DEFAULT '{}',         -- tailored files
  ats REAL,
  missing TEXT DEFAULT '[]',
  outcome TEXT DEFAULT '',        -- after applying: waiting | interview | offer | rejected | no_response
  applied_on TEXT,
  follow_up_on TEXT,
  follow_ups TEXT DEFAULT '[]',
  skip_reason TEXT DEFAULT '',
  notes TEXT DEFAULT '',
  found_at TEXT,
  updated_at TEXT
);
CREATE TABLE IF NOT EXISTS decisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT, label INTEGER, reason TEXT, text TEXT, at TEXT);
CREATE TABLE IF NOT EXISTS history (
  id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, company TEXT, location TEXT, text TEXT,
  outcome TEXT, source TEXT, UNIQUE(title, company, source));
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, started TEXT, finished TEXT, found INTEGER, new INTEGER,
  prepared INTEGER, errors TEXT);
CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT);
"""

COLS = ["id", "status", "ai_score", "ai_reasons", "fit", "tier", "fraud_level", "docs", "ats", "missing", "outcome",
        "applied_on", "follow_up_on", "follow_ups", "skip_reason", "notes", "found_at", "updated_at"]
JSON_COLS = {"ai_reasons", "docs", "missing", "follow_ups"}


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock:
            self.db.executescript(SCHEMA)
            self.db.commit()

    # ---------- jobs ----------
    def _row(self, r) -> dict:
        d = {k: r[k] for k in r.keys() if k != "job"}
        for k in JSON_COLS:
            d[k] = json.loads(d[k] or ("{}" if k == "docs" else "[]"))
        d["job"] = json.loads(r["job"])
        return d

    def get(self, job_id: str) -> dict | None:
        with self.lock:
            r = self.db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self._row(r) if r else None

    def all(self, status: str | None = None) -> list[dict]:
        with self.lock:
            q = "SELECT * FROM jobs" + (" WHERE status=?" if status else "")
            rows = self.db.execute(q, (status,) if status else ()).fetchall()
        return [self._row(r) for r in rows]

    def known_ids(self) -> set[str]:
        with self.lock:
            return {r[0] for r in self.db.execute("SELECT id FROM jobs")}

    def upsert_job(self, job: dict, **fields):
        fields.setdefault("updated_at", now())
        with self.lock:
            exists = self.db.execute("SELECT 1 FROM jobs WHERE id=?", (job["id"],)).fetchone()
            if not exists:
                fields.setdefault("found_at", now())
                fields.setdefault("status", "found")
                keys = ["id", "job"] + list(fields)
                vals = [job["id"], json.dumps(job)] + [json.dumps(v) if k in JSON_COLS else v for k, v in fields.items()]
                self.db.execute(f"INSERT INTO jobs ({','.join(keys)}) VALUES ({','.join('?' * len(keys))})", vals)
            else:
                sets = ["job=?"] + [f"{k}=?" for k in fields]
                vals = [json.dumps(job)] + [json.dumps(v) if k in JSON_COLS else v for k, v in fields.items()]
                self.db.execute(f"UPDATE jobs SET {','.join(sets)} WHERE id=?", vals + [job["id"]])
            self.db.commit()

    def update(self, job_id: str, **fields):
        fields["updated_at"] = now()
        bad = set(fields) - set(COLS) - {"job"}
        if bad:
            raise ValueError(f"unknown fields {bad}")
        sets = [f"{k}=?" for k in fields]
        vals = [json.dumps(v) if (k in JSON_COLS or k == "job") else v for k, v in fields.items()]
        with self.lock:
            self.db.execute(f"UPDATE jobs SET {','.join(sets)} WHERE id=?", vals + [job_id])
            self.db.commit()

    def delete(self, job_id: str):
        with self.lock:
            self.db.execute("DELETE FROM jobs WHERE id=?", (job_id,))
            self.db.commit()

    # ---------- decisions & history (training data) ----------
    def add_decision(self, job_id: str, label: int, reason: str, text: str):
        with self.lock:
            self.db.execute("INSERT INTO decisions (job_id,label,reason,text,at) VALUES (?,?,?,?,?)",
                            (job_id, label, reason, text, now()))
            self.db.commit()

    def decisions(self) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.db.execute("SELECT * FROM decisions ORDER BY id")]

    def add_history(self, title: str, company: str, location: str, text: str, outcome: str, source: str) -> bool:
        with self.lock:
            cur = self.db.execute("INSERT OR IGNORE INTO history (title,company,location,text,outcome,source) VALUES (?,?,?,?,?,?)",
                                  (title, company, location, text, outcome, source))
            self.db.commit()
            return cur.rowcount > 0

    def history(self) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.db.execute("SELECT * FROM history")]

    # ---------- runs & settings ----------
    def start_run(self) -> int:
        with self.lock:
            cur = self.db.execute("INSERT INTO runs (started) VALUES (?)", (now(),))
            self.db.commit()
            return cur.lastrowid

    def finish_run(self, run_id: int, found: int, new: int, prepared: int, errors: list[str]):
        with self.lock:
            self.db.execute("UPDATE runs SET finished=?, found=?, new=?, prepared=?, errors=? WHERE id=?",
                            (now(), found, new, prepared, json.dumps(errors), run_id))
            self.db.commit()

    def runs(self, n: int = 10) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (n,)).fetchall()
        return [dict(r) | {"errors": json.loads(r["errors"] or "[]")} for r in rows]

    def get_kv(self, k: str, default=None):
        with self.lock:
            r = self.db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return json.loads(r[0]) if r else default

    def set_kv(self, k: str, v):
        with self.lock:
            self.db.execute("INSERT INTO kv (k,v) VALUES (?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, json.dumps(v)))
            self.db.commit()


def add_days(iso: str, n: int) -> str:
    return (date.fromisoformat(iso) + timedelta(days=n)).isoformat()
