"""
Resilience patterns shared by every outbound call (embeddings, LLM, ...).

- call_with_retry: retries with exponential backoff + full jitter
- CircuitBreaker:  stop calling a dependency that keeps failing
"""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path

import httpx
import ollama
import requests
from github import GithubException
from github.GithubException import RateLimitExceededException

from src.observability import log_event


# ---------------------------------------------------------------------------
# Retry with exponential backoff + jitter
# ---------------------------------------------------------------------------
def _github_rate_limited(exc: GithubException) -> bool:
    headers = {k.lower(): v for k, v in (exc.headers or {}).items()}
    return exc.status in (403, 429) and (
        isinstance(exc, RateLimitExceededException)
        or "retry-after" in headers
        or headers.get("x-ratelimit-remaining") == "0"
    )


def is_transient(exc: Exception) -> bool:
    """Transient failures are worth retrying; permanent ones are not."""
    # The ollama library catches httpx.ConnectError itself and re-raises
    # Python's built-in ConnectionError, so we check for both.
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError, ConnectionError)):
        return True
    # PyGithub uses the `requests` library underneath.
    if isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)):
        return True
    if isinstance(exc, ollama.ResponseError):
        # 429 = too many requests, 5xx = server trouble. 404 (model missing)
        # or 400 (bad input) will fail the same way every time.
        return exc.status_code == 429 or exc.status_code >= 500
    if isinstance(exc, GithubException):
        # 5xx and rate limits are temporary; 401/404/422 are not.
        return exc.status >= 500 or _github_rate_limited(exc)
    return False


def server_requested_delay(exc: Exception) -> float | None:
    """Seconds the server told us to wait (Retry-After / rate-limit reset), if any."""
    if not isinstance(exc, GithubException) or not _github_rate_limited(exc):
        return None
    headers = {k.lower(): v for k, v in (exc.headers or {}).items()}
    try:
        if "retry-after" in headers:
            return float(headers["retry-after"])
        if headers.get("x-ratelimit-remaining") == "0" and "x-ratelimit-reset" in headers:
            return max(0.0, float(headers["x-ratelimit-reset"]) - time.time())
    except ValueError:
        pass
    return None


class RetryWaitTooLong(Exception):
    """The server asked us to wait longer than we are willing to (fail fast)."""

    def __init__(self, op: str, wait_s: float):
        self.wait_s = wait_s
        resume = time.strftime("%H:%M", time.localtime(time.time() + wait_s))
        super().__init__(f"{op}: rate limited; the server asks to wait {wait_s:.0f}s (until about {resume}).")


def call_with_retry(fn, *, max_retries: int, base_delay: float = 1.0, max_delay: float = 30.0,
                    max_server_wait: float = 60.0, op: str):
    """Run fn(); on transient errors retry with exponential backoff + full jitter.

    If the server says how long to wait (Retry-After / rate-limit reset), wait
    that long instead, unless it is longer than max_server_wait: then fail fast.
    """
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            if not is_transient(exc):
                raise
            server_wait = server_requested_delay(exc)
            if server_wait is not None and server_wait > max_server_wait:
                log_event("retry_wait_too_long", level=logging.WARNING, op=op, wait_s=round(server_wait))
                raise RetryWaitTooLong(op, server_wait) from exc
            if attempt == max_retries:
                raise
            if server_wait is not None:
                # Server-directed backoff, plus a little jitter.
                delay = server_wait + random.uniform(0, 1)
            else:
                # Exponential backoff: cap grows 1s, 2s, 4s, 8s...  Full jitter:
                # sleep a random time in [0, cap] so clients don't retry in sync.
                cap = min(max_delay, base_delay * (2 ** attempt))
                delay = random.uniform(0, cap)
            log_event(
                "retry_scheduled", level=logging.WARNING,
                op=op, attempt=attempt + 1, delay_s=round(delay, 2),
                server_directed=server_wait is not None, error=repr(exc)[:300],
            )
            time.sleep(delay)


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------
class CircuitOpenError(Exception):
    def __init__(self, name: str, retry_in_s: float):
        self.retry_in_s = retry_in_s
        super().__init__(f"{name} circuit is open; next attempt allowed in {retry_in_s:.0f}s")


class CircuitBreaker:
    """
    CLOSED    -> calls flow normally; consecutive failures are counted.
    OPEN      -> after `failure_threshold` failures in a row, calls fail fast
                 (no waiting on timeouts/retries) for `reset_timeout_s`.
    HALF_OPEN -> after the cool-down, ONE trial call is allowed. Success
                 closes the circuit; failure opens it again.

    State is saved to a small JSON file because each CLI run is a new
    process; without it every run would start with a fresh, closed breaker.
    """

    def __init__(self, name: str, state_file: Path, failure_threshold: int = 2, reset_timeout_s: float = 60.0):
        self.name = name
        self.state_file = state_file
        self.failure_threshold = failure_threshold
        self.reset_timeout_s = reset_timeout_s
        self.state, self.failures, self.opened_at = "closed", 0, 0.0
        self._load()

    def _load(self) -> None:
        try:
            data = json.loads(self.state_file.read_text())
            self.state, self.failures, self.opened_at = data["state"], data["failures"], data["opened_at"]
        except (OSError, ValueError, KeyError):
            pass  # no file yet or unreadable: start closed

    def _save(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps(
            {"state": self.state, "failures": self.failures, "opened_at": self.opened_at}
        ))

    def before_call(self) -> None:
        """Raise CircuitOpenError instead of letting a doomed call through."""
        if self.state == "open":
            waited = time.time() - self.opened_at
            if waited < self.reset_timeout_s:
                raise CircuitOpenError(self.name, self.reset_timeout_s - waited)
            self.state = "half_open"  # cool-down over: allow one trial call
            self._save()
            log_event("circuit_half_open", circuit=self.name)

    def record_success(self) -> None:
        if self.state != "closed" or self.failures:
            log_event("circuit_closed", circuit=self.name)
        self.state, self.failures = "closed", 0
        self._save()

    def record_failure(self) -> None:
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.failure_threshold:
            self.state, self.opened_at = "open", time.time()
            log_event("circuit_opened", level=logging.WARNING, circuit=self.name,
                      failures=self.failures, cooldown_s=self.reset_timeout_s)
        self._save()
