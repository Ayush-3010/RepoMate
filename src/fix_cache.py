"""
Fix-suggestion cache (backlog item 3), stored in SQLite (src/state_db.py).

Key = sha256(repo, issue number, issue updated_at, commit sha, model, prompt version)
  -> if ANY input changes, the key changes, so a stale answer is never served
     (content-addressed key: invalidation for free).
TTL   : entries older than FIX_CACHE_TTL_DAYS are treated as misses and deleted (lazy expiry).
LRU   : only the FIX_CACHE_MAX_ENTRIES most recently used entries are kept.
Stats : hits / misses persisted, so the hit ratio covers all runs.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from src import state_db
from src.config import Settings
from src.observability import log_event
from src.retriever import Hit

CACHE_NAME = "fix_suggestion"


def repo_commit(repo_root: Path) -> tuple[str | None, str]:
    """(commit sha, reason). sha is None when caching would be unsafe."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True,
                             text=True, timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo_root, capture_output=True,
                               text=True, timeout=10, check=True).stdout.strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return None, "not a git repository"
    if dirty:
        # The commit no longer describes the code the LLM sees.
        return None, "uncommitted changes in the repo"
    return sha, ""


@dataclass
class CachedFix:
    answer: str
    hits: list[Hit]
    created_at: float
    hit_count: int

    @property
    def age_s(self) -> float:
        return time.time() - self.created_at


class FixCache:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.ttl_s = settings.fix_cache_ttl_days * 86400
        self.max_entries = settings.fix_cache_max_entries

    @staticmethod
    def make_key(repo: str, issue_number: int, issue_updated_at: str, commit_sha: str,
                 model: str, prompt_version: str) -> str:
        raw = "|".join([repo.lower(), str(issue_number), issue_updated_at, commit_sha, model, prompt_version])
        return hashlib.sha256(raw.encode()).hexdigest()

    # -- stats --------------------------------------------------------------
    def _count(self, conn, field: str) -> None:
        conn.execute(f"INSERT INTO cache_stats(cache_name, {field}) VALUES (?, 1) "
                     f"ON CONFLICT(cache_name) DO UPDATE SET {field} = {field} + 1", (CACHE_NAME,))

    def stats(self) -> dict:
        conn = state_db.connect(self.settings)
        row = conn.execute("SELECT hits, misses FROM cache_stats WHERE cache_name = ?", (CACHE_NAME,)).fetchone()
        entries = conn.execute("SELECT COUNT(*) FROM fix_cache").fetchone()[0]
        conn.close()
        hits, misses = (row["hits"], row["misses"]) if row else (0, 0)
        total = hits + misses
        return {"hits": hits, "misses": misses, "entries": entries,
                "hit_ratio": round(hits / total, 3) if total else 0.0}

    # -- read ---------------------------------------------------------------
    def get(self, key: str) -> CachedFix | None:
        now = time.time()
        conn = state_db.connect(self.settings)
        with conn:  # one transaction
            row = conn.execute("SELECT * FROM fix_cache WHERE cache_key = ?", (key,)).fetchone()
            if row and now - row["created_at"] > self.ttl_s:
                conn.execute("DELETE FROM fix_cache WHERE cache_key = ?", (key,))  # lazy TTL expiry
                log_event("cache_expired", cache=CACHE_NAME, age_days=round((now - row["created_at"]) / 86400, 1))
                row = None
            if row is None:
                self._count(conn, "misses")
                result = None
            else:
                self._count(conn, "hits")
                conn.execute("UPDATE fix_cache SET last_accessed_at = ?, hit_count = hit_count + 1 "
                             "WHERE cache_key = ?", (now, key))  # LRU bookkeeping
                hits = [Hit(**h) for h in json.loads(row["hits_json"])]
                result = CachedFix(row["answer"], hits, row["created_at"], row["hit_count"] + 1)
        conn.close()
        stats = self.stats()
        log_event("cache_hit" if result else "cache_miss", cache=CACHE_NAME, key=key[:12], **stats)
        return result

    # -- write --------------------------------------------------------------
    def put(self, key: str, *, repo: str, issue_number: int, issue_updated_at: str, commit_sha: str,
            model: str, prompt_version: str, answer: str, hits: list[Hit]) -> None:
        now = time.time()
        hits_json = json.dumps([asdict(h) for h in hits])
        conn = state_db.connect(self.settings)
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO fix_cache(cache_key, repo, issue_number, issue_updated_at, commit_sha, "
                "model, prompt_version, answer, hits_json, created_at, last_accessed_at, hit_count) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)",
                (key, repo, issue_number, issue_updated_at, commit_sha, model, prompt_version,
                 answer, hits_json, now, now),
            )
            # LRU eviction: keep only the most recently used max_entries rows.
            evicted = conn.execute(
                "DELETE FROM fix_cache WHERE cache_key NOT IN "
                "(SELECT cache_key FROM fix_cache ORDER BY last_accessed_at DESC LIMIT ?)",
                (self.max_entries,),
            ).rowcount
        conn.close()
        log_event("cache_put", cache=CACHE_NAME, key=key[:12], evicted_lru=evicted)

    # -- maintenance (used by the cleaner) -----------------------------------
    def invalidate(self, repo: str, issue_number: int, dry_run: bool = True) -> list[dict]:
        """Targeted purge: every cached answer for one issue, whatever its age or
        version (like purging one URL from a CDN). Deletes them unless dry_run."""
        where = "WHERE lower(repo) = lower(?) AND issue_number = ?"
        conn = state_db.connect(self.settings)
        rows = [dict(r) for r in conn.execute(
            "SELECT cache_key, repo, issue_number, prompt_version, commit_sha, created_at, last_accessed_at, "
            f"LENGTH(answer) + LENGTH(hits_json) AS size FROM fix_cache {where}", (repo, issue_number)).fetchall()]
        if not dry_run and rows:
            with conn:
                conn.execute(f"DELETE FROM fix_cache {where}", (repo, issue_number))
            log_event("cache_invalidated", cache=CACHE_NAME, repo=repo, issue_number=issue_number, entries=len(rows))
        conn.close()
        return rows

    def purge(self, older_than_s: float | None = None, dry_run: bool = True) -> list[dict]:
        """Entries past the TTL (or older than older_than_s). Deletes them unless dry_run."""
        limit = min(self.ttl_s, older_than_s) if older_than_s is not None else self.ttl_s
        cutoff = time.time() - limit
        conn = state_db.connect(self.settings)
        rows = [dict(r) for r in conn.execute(
            "SELECT cache_key, repo, issue_number, created_at, last_accessed_at, LENGTH(answer) + LENGTH(hits_json) AS size "
            "FROM fix_cache WHERE created_at < ?", (cutoff,)).fetchall()]
        if not dry_run and rows:
            with conn:
                conn.execute("DELETE FROM fix_cache WHERE created_at < ?", (cutoff,))
        conn.close()
        return rows
