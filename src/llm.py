"""
LLM providers behind one interface (Ollama now; hosted later via LLM_PROVIDER).

The agent only calls  llm.stream_chat(messages)  and reads  llm.last_stats.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator, Protocol

import ollama

from src.config import Settings
from src.resilience import CircuitBreaker, CircuitOpenError, call_with_retry, is_transient


@dataclass
class GenerationStats:
    model: str = ""
    time_to_first_token_s: float = 0.0
    total_s: float = 0.0
    prompt_tokens: int = 0      # actual count reported by the provider
    output_tokens: int = 0
    truncated: bool = False     # answer hit the max-output-token limit


@dataclass
class TokenUsage:
    """Running totals for one process (one CLI run), across every LLM call."""

    calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens

    def as_dict(self) -> dict:
        return {"llm_calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "output_tokens": self.output_tokens, "total_tokens": self.total_tokens}


class LLMError(Exception):
    """Any LLM failure. `partial` holds text received before a mid-stream failure."""

    def __init__(self, message: str, partial: str = ""):
        super().__init__(message)
        self.partial = partial


class LLM(Protocol):
    model: str
    last_stats: GenerationStats
    usage: TokenUsage

    def stream_chat(self, messages: list[dict], max_output_tokens: int | None = None) -> Iterator[str]: ...


class OllamaLLM:
    def __init__(self, settings: Settings, breaker: CircuitBreaker):
        self.model = settings.llm_model
        self.settings = settings
        self.breaker = breaker
        self.last_stats = GenerationStats(model=self.model)
        self.usage = TokenUsage()
        # This timeout is an IDLE timeout: max seconds with no bytes received.
        # It must exceed prompt-reading time (~100s for a big prompt on CPU).
        self._client = ollama.Client(host=settings.ollama_host, timeout=settings.llm_idle_timeout_s)

    def stream_chat(self, messages: list[dict], max_output_tokens: int | None = None) -> Iterator[str]:
        s = self.settings
        max_out = max_output_tokens or s.llm_max_output_tokens
        self.breaker.before_call()  # raises CircuitOpenError -> fail fast
        stats = self.last_stats = GenerationStats(model=self.model)
        start = time.perf_counter()

        def open_stream():
            # Ollama only sends the request when we ask for the first chunk,
            # so connection errors surface here, inside the retry wrapper.
            stream = self._client.chat(
                model=self.model, messages=messages, stream=True,
                options={
                    "num_ctx": s.llm_num_ctx,           # explicit: never rely on the default window
                    "num_predict": max_out,             # hard cap on answer length
                    "temperature": s.llm_temperature,
                },
            )
            return next(stream), stream

        # Retries happen ONLY before the first token. Once text is streaming
        # to the screen, a retry would print the answer twice.
        try:
            first, stream = call_with_retry(open_stream, max_retries=s.llm_max_retries, op="ollama_chat")
        except ollama.ResponseError as e:
            if is_transient(e):
                self.breaker.record_failure()
            if e.status_code == 404:
                raise LLMError(f"Model '{self.model}' not found. Run: ollama pull {self.model}") from e
            raise LLMError(f"Ollama error {e.status_code}: {e.error}") from e
        except Exception as e:
            if is_transient(e):
                self.breaker.record_failure()
                raise LLMError(f"Ollama unreachable or timed out ({type(e).__name__}).") from e
            raise

        stats.time_to_first_token_s = time.perf_counter() - start
        received: list[str] = []
        try:
            for part in _chain(first, stream):
                text = part.message.content or ""
                if text:
                    received.append(text)
                    yield text
                if part.done:
                    stats.prompt_tokens = part.prompt_eval_count or 0
                    stats.output_tokens = part.eval_count or 0
                    stats.truncated = part.done_reason == "length"
                    self.usage.calls += 1
                    self.usage.prompt_tokens += stats.prompt_tokens
                    self.usage.output_tokens += stats.output_tokens
                # Overall deadline: the idle timeout can't catch a model that
                # keeps talking slowly forever.
                if time.perf_counter() - start > s.llm_deadline_s:
                    raise TimeoutError(f"answer exceeded the {s.llm_deadline_s:.0f}s deadline")
        except Exception as e:
            self.breaker.record_failure()
            raise LLMError(f"Stream failed mid-answer: {e}", partial="".join(received)) from e
        finally:
            stats.total_s = time.perf_counter() - start

        self.breaker.record_success()


def _chain(first, rest):
    yield first
    yield from rest


def get_llm(settings: Settings) -> LLM:
    """Factory: pick the provider from config. Hosted providers slot in here."""
    if settings.llm_provider == "ollama":
        breaker = CircuitBreaker(
            name="ollama_llm",
            state_file=settings.state_dir / "circuit_ollama_llm.json",
            failure_threshold=settings.cb_failure_threshold,
            reset_timeout_s=settings.cb_reset_timeout_s,
        )
        return OllamaLLM(settings, breaker)
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r}")


__all__ = ["LLM", "LLMError", "CircuitOpenError", "GenerationStats", "TokenUsage", "get_llm"]
