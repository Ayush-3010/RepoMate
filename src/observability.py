"""
Observability: run IDs, structured (JSON) logs, and simple metrics.

- run ID (trace ID): a short random ID created once per command run. Every
  log line carries it, so you can pull out everything one run did with
  e.g.  Select-String <run_id> logs\\repomate.jsonl
- structured logs: each line is a JSON object ({"event": ..., "path": ...})
  instead of free text, so it can be filtered and parsed by tools later.
- metrics: named counters and timers, logged as one summary event.
"""

from __future__ import annotations

import contextvars
import json
import logging
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

# A ContextVar holds "the current run ID" without passing it to every function.
_run_id: contextvars.ContextVar[str] = contextvars.ContextVar("run_id", default="-")

LOGGER_NAME = "repomate"


def new_run_id() -> str:
    run_id = uuid.uuid4().hex[:12]
    _run_id.set(run_id)
    return run_id


def current_run_id() -> str:
    return _run_id.get()


class JsonFormatter(logging.Formatter):
    """Turn a log record into one JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "run_id": current_run_id(),
            "event": record.getMessage(),
        }
        # Extra key/values passed via log_event(..., path="x") end up here.
        entry.update(getattr(record, "fields", {}))
        if record.exc_info:
            entry["error"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def setup_logging(log_file: Path) -> logging.Logger:
    """Send JSON logs to a file. The console stays free for rich output."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:  # avoid duplicate handlers if called twice
        handler = logging.FileHandler(log_file, encoding="utf-8")
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    return logger


def log_event(event: str, level: int = logging.INFO, **fields) -> None:
    """log_event("file_skipped", path="a.png", reason="binary")"""
    logging.getLogger(LOGGER_NAME).log(level, event, extra={"fields": fields})


class Metrics:
    """Counters (how many) and timers (how long) for one run."""

    def __init__(self) -> None:
        self.counters: Counter[str] = Counter()
        self.timings: dict[str, float] = {}
        self._start = time.perf_counter()

    def incr(self, name: str, n: int = 1) -> None:
        self.counters[name] += n

    def add_time(self, name: str, seconds: float) -> None:
        self.timings[name] = self.timings.get(name, 0.0) + seconds

    def elapsed(self) -> float:
        return time.perf_counter() - self._start

    def snapshot(self) -> dict:
        return {
            "counters": dict(self.counters),
            "timings_s": {k: round(v, 2) for k, v in self.timings.items()},
            "total_s": round(self.elapsed(), 2),
        }
