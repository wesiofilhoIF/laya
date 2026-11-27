from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class TeacherCache:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, model_id TEXT NOT NULL, purpose TEXT NOT NULL, response_json TEXT NOT NULL, created_at TEXT NOT NULL)")

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=20)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA busy_timeout=5000")
        return db

    @staticmethod
    def key(model_id: str, purpose: str, system: str, prompt: str) -> str:
        raw = "\0".join((model_id, purpose, system, prompt)).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def get(self, key: str):
        with self._connect() as db:
            row = db.execute("SELECT response_json FROM responses WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, model_id: str, purpose: str, value: dict):
        with self._connect() as db:
            db.execute("INSERT OR REPLACE INTO responses VALUES (?, ?, ?, ?, ?)", (key, model_id, purpose, json.dumps(value, ensure_ascii=False), datetime.now(timezone.utc).isoformat()))
