"""
Embedding providers behind one interface.

The rest of RepoMate depends only on the Embedder protocol. Adding a hosted
provider later = write a new class + register it in get_embedder().
"""

from __future__ import annotations

from typing import Protocol

import httpx
import ollama

from src.config import Settings
from src.resilience import call_with_retry  # shared retry policy (backoff + jitter)

# nomic-embed-text was trained with these task prefixes; using them noticeably
# improves retrieval quality. Documents and queries get different prefixes.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


class Embedder(Protocol):
    """Anything that can turn text into vectors."""

    model: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class EmbeddingError(Exception):
    pass


class OllamaEmbedder:
    def __init__(self, model: str, host: str, timeout_s: float, max_retries: int):
        self.model = model
        self.max_retries = max_retries
        # timeout: one hung request can't freeze the whole run.
        self._client = ollama.Client(host=host, timeout=timeout_s)

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        try:
            resp = call_with_retry(
                lambda: self._client.embed(model=self.model, input=inputs),
                max_retries=self.max_retries,
                op="ollama_embed",
            )
        except ollama.ResponseError as e:
            raise EmbeddingError(f"Ollama error {e.status_code}: {e.error}") from e
        except (httpx.ConnectError, ConnectionError) as e:
            raise EmbeddingError("Cannot reach Ollama. Is it running? (try: ollama serve)") from e
        except httpx.TimeoutException as e:
            raise EmbeddingError("Ollama timed out repeatedly.") from e
        return [list(v) for v in resp.embeddings]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([DOC_PREFIX + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([QUERY_PREFIX + text])[0]


def get_embedder(settings: Settings) -> Embedder:
    """Factory: pick the provider from config. No caller changes needed later."""
    if settings.embed_provider == "ollama":
        return OllamaEmbedder(
            model=settings.embed_model,
            host=settings.ollama_host,
            timeout_s=settings.embed_timeout_s,
            max_retries=settings.embed_max_retries,
        )
    raise ValueError(f"Unknown EMBED_PROVIDER: {settings.embed_provider!r}")
