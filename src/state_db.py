"""
Small SQLite database for state that must survive between runs:

  fix_cache       cached fix suggestions               (backlog item 3)
  cache_stats     hit / miss counters per cache        (item 3, hit ratio)
  resource_usage  last time each clone / index was used (item 4, LRU eviction)

SQLite = a full SQL database in one file, built into Python, no server.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from src.config import Settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS fix_cache (
    cache_key        TEXT PRIMARY KEY,
    repo             TEXT NOT NULL,
    issue_number     INTEGER NOT NULL,
    issue_updated_at TEXT NOT NULL,
    commit_sha       TEXT NOT NULL,
    model            TEXT NOT NULL,
    prompt_version   TEXT NOT NULL,
    answer           TEXT NOT NULL,
    hits_json        TEXT NOT NULL,
    created_at       REAL NOT NULL,
    last_accessed_at REAL NOT NULL,
    hit_count        INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_fix_cache_lru ON fix_cache(last_accessed_at);

CREATE TABLE IF NOT EXISTS cache_stats (
    cache_name TEXT PRIMARY KEY,
    hits       INTEGER NOT NULL DEFAULT 0,
    misses     INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS resource_usage (
    kind         TEXT NOT NULL,   -- 'repo' (clone folder) or 'collection' (Chroma index)
    name         TEXT NOT NULL,
    path         TEXT,
    last_used_at REAL NOT NULL,
    PRIMARY KEY (kind, name)
);
"""


def connect(settings: Settings) -> sqlite3.Connection:
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.state_dir / "repomate.db", timeout=5.0)  # busy_timeout: wait 5s on a lock
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")  # readers don't block the writer (two terminals at once)
    conn.executescript(SCHEMA)               # idempotent: safe to run every time
    return conn


def touch(settings: Settings, kind: str, name: str, path: Path | str | None = None) -> None:
    """Record that a resource was just used (feeds LRU eviction in the cleaner)."""
    with connect(settings) as conn:
        conn.execute(
            "INSERT INTO resource_usage(kind, name, path, last_used_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(kind, name) DO UPDATE SET last_used_at = excluded.last_used_at, "
            "path = COALESCE(excluded.path, resource_usage.path)",
            (kind, name, str(path) if path else None, time.time()),
        )
    conn.close()


def last_used(settings: Settings, kind: str) -> dict[str, float]:
    """name -> last_used_at for one kind of resource."""
    with connect(settings) as conn:
        rows = conn.execute("SELECT name, last_used_at FROM resource_usage WHERE kind = ?", (kind,)).fetchall()
    conn.close()
    return {r["name"]: r["last_used_at"] for r in rows}


def forget(settings: Settings, kind: str, name: str) -> None:
    with connect(settings) as conn:
        conn.execute("DELETE FROM resource_usage WHERE kind = ? AND name = ?", (kind, name))
    conn.close()
