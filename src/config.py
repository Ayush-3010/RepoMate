"""
Central configuration for RepoMate.

Every tunable value is read here, once, from environment variables (.env).
Other modules receive a Settings object instead of calling os.getenv
themselves, so swapping a model or provider is a config change only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Project root = the folder that contains src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


@dataclass(frozen=True)
class Settings:
    # Providers (only "ollama" exists for now; Gemini/Groq slot in later)
    embed_provider: str
    embed_model: str
    llm_model: str
    ollama_host: str

    # Storage locations
    chroma_dir: Path
    repos_dir: Path
    log_file: Path

    # Indexing limits
    max_file_bytes: int
    chunk_lines: int
    chunk_overlap: int
    embed_batch_size: int

    # Resilience for calls to the embedding provider
    embed_timeout_s: float
    embed_max_retries: int

    # LLM (fix suggestions)
    llm_provider: str
    llm_num_ctx: int            # context window we ask Ollama for (prompt + answer)
    llm_max_output_tokens: int  # reserved for the answer inside num_ctx
    llm_temperature: float
    llm_idle_timeout_s: float   # max wait with NO data (covers slow prompt reading)
    llm_deadline_s: float       # max total time for one whole answer
    llm_max_retries: int

    # Circuit breaker for the LLM
    cb_failure_threshold: int
    cb_reset_timeout_s: float
    state_dir: Path             # SQLite state DB + circuit file (never touched by the cleaner)

    # Token-saving limits (backlog item 2)
    max_context_chunks: int     # retrieved chunks sent to the LLM, per request
    chat_max_output_tokens: int # hard cap for chat answers (fix suggestions use llm_max_output_tokens)

    # Fix-suggestion cache (backlog item 3)
    fix_cache_ttl_days: float
    fix_cache_max_entries: int


def load_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    return Settings(
        embed_provider=os.getenv("EMBED_PROVIDER", "ollama"),
        embed_model=os.getenv("EMBED_MODEL", "nomic-embed-text"),
        llm_model=os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b"),
        ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        chroma_dir=PROJECT_ROOT / os.getenv("CHROMA_DIR", "chroma_db"),
        repos_dir=PROJECT_ROOT / os.getenv("REPOS_DIR", "workspace/repos"),
        log_file=PROJECT_ROOT / os.getenv("LOG_FILE", "logs/repomate.jsonl"),
        max_file_bytes=_int("MAX_FILE_BYTES", 512 * 1024),
        chunk_lines=_int("CHUNK_LINES", 60),
        chunk_overlap=_int("CHUNK_OVERLAP", 10),
        embed_batch_size=_int("EMBED_BATCH_SIZE", 32),
        embed_timeout_s=_float("EMBED_TIMEOUT_S", 120.0),
        embed_max_retries=_int("EMBED_MAX_RETRIES", 4),
        llm_provider=os.getenv("LLM_PROVIDER", "ollama"),
        llm_num_ctx=_int("LLM_NUM_CTX", 8192),
        llm_max_output_tokens=_int("LLM_MAX_OUTPUT_TOKENS", 1500),
        llm_temperature=_float("LLM_TEMPERATURE", 0.2),
        llm_idle_timeout_s=_float("LLM_IDLE_TIMEOUT_S", 300.0),
        llm_deadline_s=_float("LLM_DEADLINE_S", 900.0),
        llm_max_retries=_int("LLM_MAX_RETRIES", 2),
        cb_failure_threshold=_int("CB_FAILURE_THRESHOLD", 2),
        cb_reset_timeout_s=_float("CB_RESET_TIMEOUT_S", 60.0),
        state_dir=PROJECT_ROOT / os.getenv("STATE_DIR", "state"),
        max_context_chunks=_int("MAX_CONTEXT_CHUNKS", 5),
        chat_max_output_tokens=_int("CHAT_MAX_OUTPUT_TOKENS", 700),
        fix_cache_ttl_days=_float("FIX_CACHE_TTL_DAYS", 7.0),
        fix_cache_max_entries=_int("FIX_CACHE_MAX_ENTRIES", 100),
    )
