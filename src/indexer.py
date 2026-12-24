"""
Repo indexer (Step 2).

Pipeline:  resolve repo -> walk files -> filter -> hash (cache check)
           -> chunk -> embed (batched) -> upsert into Chroma

Run:  python -m src.indexer <local-path | owner/repo | github URL> [--reset]
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import chromadb
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from src import state_db
from src.config import Settings, load_settings
from src.embeddings import Embedder, EmbeddingError, get_embedder
from src.observability import Metrics, log_event, new_run_id, setup_logging

# ---------------------------------------------------------------------------
# Filtering rules
# ---------------------------------------------------------------------------
SKIP_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".eggs", ".idea",
    "dist", "build", ".next", "target", "site-packages", "chroma_db",
}
BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".svgz", ".pdf",
    ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".jar", ".war",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".o", ".a", ".lib", ".pyc", ".pyo",
    ".class", ".woff", ".woff2", ".ttf", ".otf", ".eot", ".mp3", ".mp4", ".wav",
    ".avi", ".mov", ".webm", ".db", ".sqlite", ".sqlite3", ".parquet", ".pkl",
    ".npy", ".npz", ".h5", ".onnx", ".pt", ".safetensors",
}
SKIP_SUFFIXES = (".min.js", ".min.css", ".map")
LOCK_FILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "uv.lock",
    "Cargo.lock", "composer.lock", "Gemfile.lock", "Pipfile.lock",
}
LANGUAGES = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript", ".ts": "typescript",
    ".tsx": "typescript", ".java": "java", ".go": "go", ".rs": "rust", ".rb": "ruby",
    ".php": "php", ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp", ".cs": "csharp",
    ".kt": "kotlin", ".swift": "swift", ".md": "markdown", ".rst": "rst",
    ".txt": "text", ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
    ".html": "html", ".css": "css", ".sh": "shell", ".ps1": "powershell", ".sql": "sql",
}
# A single chunk never exceeds this many characters (protects against
# minified one-line files blowing past the embedding model's context window).
MAX_CHUNK_CHARS = 4000


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict


# ---------------------------------------------------------------------------
# 1. Resolve the repo: local folder, or clone from GitHub
# ---------------------------------------------------------------------------
GITHUB_RE = re.compile(r"^(?:https?://github\.com/)?([\w.-]+)/([\w.-]+?)(?:\.git)?/?$")


def _git(args: list[str], cwd: Path | None = None) -> None:
    # timeout: a stuck network clone can't hang RepoMate forever.
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, timeout=600)


def resolve_repo(target: str, settings: Settings, console: Console) -> tuple[Path, str]:
    """Return (local folder, short label). Clones or updates if given owner/repo."""
    local = Path(target).expanduser()
    if local.is_dir():
        return local.resolve(), local.resolve().name

    m = GITHUB_RE.match(target)
    if not m:
        raise SystemExit(f"Not a folder and not a GitHub repo: {target!r}")
    owner, name = m.group(1), m.group(2)
    dest = settings.repos_dir / f"{owner}__{name}"
    url = f"https://github.com/{owner}/{name}.git"

    if (dest / ".git").is_dir():
        console.print(f"Updating existing clone in [cyan]{dest}[/] ...")
        try:
            _git(["pull", "--ff-only"], cwd=dest)
            log_event("repo_updated", repo=f"{owner}/{name}", path=str(dest))
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            # Degrade gracefully: index the copy we already have.
            log_event("repo_update_failed", level=logging.WARNING, error=str(e))
            console.print("[yellow]git pull failed; indexing the existing copy.[/]")
    else:
        console.print(f"Cloning [cyan]{url}[/] (shallow) ...")
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            # --depth 1: only the latest commit, much faster and smaller.
            _git(["clone", "--depth", "1", url, str(dest)])
        except subprocess.CalledProcessError as e:
            raise SystemExit(f"git clone failed: {e.stderr.strip()}")
        log_event("repo_cloned", repo=f"{owner}/{name}", path=str(dest))
    return dest.resolve(), f"{owner}__{name}"


def collection_name_for(repo_root: Path, label: str) -> str:
    """One Chroma collection per repo. Chroma names: 3-63 chars of [a-zA-Z0-9._-]."""
    slug = re.sub(r"[^a-zA-Z0-9._-]", "-", label)[:40].strip("-._") or "repo"
    path_hash = hashlib.sha1(str(repo_root).lower().encode()).hexdigest()[:8]
    return f"repo-{slug}-{path_hash}"


# ---------------------------------------------------------------------------
# 2. Walk + filter files
# ---------------------------------------------------------------------------
def iter_candidate_files(root: Path, metrics: Metrics):
    """Yield (relative posix path, absolute path) for files worth indexing."""
    for dirpath, dirnames, filenames in os.walk(root):
        # Editing dirnames in place tells os.walk not to descend into them.
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info")]
        for fname in filenames:
            abs_path = Path(dirpath) / fname
            rel = abs_path.relative_to(root).as_posix()
            lower = fname.lower()
            if Path(lower).suffix in BINARY_EXTS or lower.endswith(SKIP_SUFFIXES):
                metrics.incr("skipped.binary_ext")
                continue
            if fname in LOCK_FILES:
                metrics.incr("skipped.lockfile")
                continue
            yield rel, abs_path


def read_text(abs_path: Path, max_bytes: int) -> tuple[bytes | None, str | None, str | None]:
    """Return (raw bytes, decoded text, skip_reason). Exactly one of text/reason is set."""
    try:
        size = abs_path.stat().st_size
        if size > max_bytes:
            return None, None, "too_large"
        if size == 0:
            return None, None, "empty"
        raw = abs_path.read_bytes()
    except OSError:
        return None, None, "unreadable"
    if b"\x00" in raw[:8192]:  # NUL byte => almost certainly binary
        return None, None, "binary_content"
    try:
        return raw, raw.decode("utf-8-sig"), None
    except UnicodeDecodeError:
        return None, None, "not_utf8"


# ---------------------------------------------------------------------------
# 3. Chunking
# ---------------------------------------------------------------------------
def chunk_lines(text: str, max_lines: int, overlap: int) -> list[tuple[int, int, str]]:
    """Split into overlapping line windows. Returns (start_line, end_line, text), 1-based."""
    lines = text.splitlines(keepends=True)
    chunks: list[tuple[int, int, str]] = []
    start = 0
    while start < len(lines):
        end, size = start, 0
        # Grow the window until it hits max_lines or MAX_CHUNK_CHARS
        # (always take at least one line so we make progress).
        while end < len(lines) and end - start < max_lines and (end == start or size + len(lines[end]) <= MAX_CHUNK_CHARS):
            size += len(lines[end])
            end += 1
        body = "".join(lines[start:end])
        if body.strip():
            chunks.append((start + 1, end, body))
        if end >= len(lines):
            break
        # Step back `overlap` lines so neighbouring chunks share context.
        start = max(end - overlap, start + 1)
    return chunks


# Function-level chunking -----------------------------------------------------
# Code is split at function/class boundaries, so two bugs in two functions land
# in two chunks. Bump CHUNKER_VERSION whenever chunking changes: it is part of
# the index fingerprint, so every repo is re-chunked automatically.
CHUNKER_VERSION = "fn-v1"
MIN_BLOCK_LINES = 3  # blocks with fewer non-blank lines are merged into the next block

_JS_BOUNDARIES = [
    re.compile(r"^\s*(export\s+)?(default\s+)?(async\s+)?function\b"),
    re.compile(r"^\s*(export\s+)?(const|let|var)\s+[\w$]+\s*=\s*(async\s+)?(function\b|\([^)]*\)\s*=>|[\w$]+\s*=>)"),
    re.compile(r"^\s*(export\s+)?(default\s+)?(abstract\s+)?class\s+\w+"),
    # class methods: "  name(args) {" / "  async name(args): Type {", but not if/for/while/...
    re.compile(r"^\s+(static\s+)?(async\s+)?(?!(if|for|while|switch|catch|return|function)\b)[\w$]+\s*\([^)]*\)\s*(:\s*[^={]+)?\{\s*$"),
]
_PY_BOUNDARIES = [
    re.compile(r"^\s*(async\s+)?def\s+\w+"),
    re.compile(r"^\s*class\s+\w+"),
    re.compile(r"^\s*@[\w.]+"),  # a decorator starts the block of the def below it
]
BOUNDARIES = {"javascript": _JS_BOUNDARIES, "typescript": _JS_BOUNDARIES, "python": _PY_BOUNDARIES}
# Comment / decorator lines directly above a function belong to that function.
_ATTACHED_ABOVE_RE = re.compile(r"^\s*(//|/\*|\*|#|@)")


def block_spans(lines: list[str], language: str) -> list[tuple[int, int]] | None:
    """0-based [start, end) spans at function/class boundaries; None if the language isn't supported."""
    patterns = BOUNDARIES.get(language)
    if not patterns:
        return None
    starts = [0]
    for i, line in enumerate(lines):
        if i == 0 or not any(p.match(line) for p in patterns):
            continue
        j = i
        while j > 0 and _ATTACHED_ABOVE_RE.match(lines[j - 1]):
            j -= 1
        if j > starts[-1]:
            starts.append(j)
    spans = list(zip(starts, starts[1:] + [len(lines)]))

    def tiny(s: int, e: int) -> bool:
        return sum(1 for ln in lines[s:e] if ln.strip()) < MIN_BLOCK_LINES

    merged: list[tuple[int, int]] = []
    carry: int | None = None
    for s, e in spans:
        if carry is not None:
            s, carry = carry, None
        if tiny(s, e) and e < len(lines):
            carry = s  # e.g. a one-line helper: glue it to the next block
            continue
        merged.append((s, e))
    if len(merged) > 1 and tiny(*merged[-1]):  # e.g. a closing "});" at the end of the file
        (s0, _), (_, e1) = merged[-2], merged[-1]
        merged[-2:] = [(s0, e1)]
    return merged


def chunk_spans(text: str, language: str, max_lines: int, overlap: int) -> list[tuple[int, int, str]]:
    """Chunks as (start_line, end_line, text), 1-based.

    Supported code (Python, JS, TS): one chunk per function/class block; a block
    longer than max_lines is still split into overlapping windows.
    Everything else (docs, CSS, HTML...): overlapping line windows.
    """
    lines = text.splitlines(keepends=True)
    blocks = block_spans([ln.rstrip("\r\n") for ln in lines], language)
    if blocks is None:
        return chunk_lines(text, max_lines, overlap)
    out: list[tuple[int, int, str]] = []
    for s, e in blocks:
        while e > s and not lines[e - 1].strip():  # drop trailing blank lines
            e -= 1
        if e == s:
            continue
        for ws, we, body in chunk_lines("".join(lines[s:e]), max_lines, overlap):
            out.append((s + ws, s + we, body))
    return out


def index_fingerprint(settings: Settings) -> str:
    """Everything stored chunks depend on besides file content (cache key for the whole index)."""
    return f"{settings.embed_model}|{CHUNKER_VERSION}|{settings.chunk_lines}|{settings.chunk_overlap}|{MAX_CHUNK_CHARS}"


def make_chunks(rel_path: str, text: str, file_hash: str, settings: Settings) -> list[Chunk]:
    language = LANGUAGES.get(Path(rel_path).suffix.lower(), "other")
    result = []
    for start, end, body in chunk_spans(text, language, settings.chunk_lines, settings.chunk_overlap):
        # Idempotency key: same path + lines + content => same ID every run,
        # so re-running (even after a crash) overwrites instead of duplicating.
        chunk_id = hashlib.sha1(f"{rel_path}:{start}:{end}:{file_hash}".encode()).hexdigest()
        result.append(Chunk(
            id=chunk_id,
            text=body,
            metadata={
                "path": rel_path, "start_line": start, "end_line": end,
                "language": language, "file_hash": file_hash,
            },
        ))
    return result


# ---------------------------------------------------------------------------
# 4. Embed + store
# ---------------------------------------------------------------------------
def flush(buffer: list[Chunk], collection, embedder: Embedder, settings: Settings, metrics: Metrics) -> None:
    """Embed every chunk in the buffer, then write them all in ONE upsert.

    The buffer only ever holds whole files, so a file's chunks are saved all
    together or not at all. A crash can't leave a half-indexed file that the
    cache would wrongly treat as done.
    """
    if not buffer:
        return
    vectors: list[list[float]] = []
    t0 = time.perf_counter()
    for i in range(0, len(buffer), settings.embed_batch_size):
        batch = buffer[i : i + settings.embed_batch_size]
        # Put the file path in front of the code: the path itself carries
        # meaning ("auth/login.py") that helps retrieval.
        inputs = [f"File: {c.metadata['path']} (lines {c.metadata['start_line']}-{c.metadata['end_line']})\n{c.text}" for c in batch]
        vectors.extend(embedder.embed_documents(inputs))
        metrics.incr("embed.calls")
    metrics.add_time("embedding", time.perf_counter() - t0)

    collection.upsert(
        ids=[c.id for c in buffer],
        embeddings=vectors,
        documents=[c.text for c in buffer],
        metadatas=[c.metadata for c in buffer],
    )
    metrics.incr("chunks.embedded", len(buffer))
    buffer.clear()


def open_chroma(settings: Settings):
    """One place that opens the on-disk Chroma DB (used by indexer and retriever)."""
    return chromadb.PersistentClient(
        path=str(settings.chroma_dir),
        settings=chromadb.config.Settings(anonymized_telemetry=False),
    )


def index_repo(repo_root: Path, label: str, settings: Settings, console: Console, reset: bool = False) -> Metrics:
    metrics = Metrics()
    db = open_chroma(settings)
    name = collection_name_for(repo_root, label)
    fingerprint = index_fingerprint(settings)
    if reset:
        try:
            db.delete_collection(name)
            log_event("collection_reset", collection=name)
        except Exception:
            pass  # didn't exist yet
    else:
        try:
            old = db.get_collection(name)
        except Exception:
            old = None  # first time this repo is indexed
        old_fp = (old.metadata or {}).get("index_fingerprint") if old is not None else None
        if old is not None and old_fp != fingerprint:
            # The per-file cache only compares file content. If chunking or the
            # embedding model changed, EVERY stored chunk is stale, even for
            # unchanged files: rebuild this repo's index from scratch.
            db.delete_collection(name)
            log_event("index_rebuild", collection=name, old_fingerprint=old_fp, new_fingerprint=fingerprint)
            console.print(f"[yellow]Index settings changed ({old_fp or 'none'} -> {fingerprint}); "
                          "rebuilding this repo's index.[/]")
    collection = db.get_or_create_collection(
        name=name,
        embedding_function=None,  # we supply vectors ourselves via the Embedder
        metadata={"hnsw:space": "cosine", "repo_root": str(repo_root), "embed_model": settings.embed_model,
                  "index_fingerprint": fingerprint},
    )
    log_event("index_started", repo=label, repo_root=str(repo_root), collection=name)

    # Cache lookup table: path -> file_hash of what's already stored.
    existing = collection.get(include=["metadatas"])
    stored_hash = {m["path"]: m["file_hash"] for m in existing["metadatas"]}

    embedder = get_embedder(settings)
    files = list(iter_candidate_files(repo_root, metrics))
    seen_paths: set[str] = set()
    buffer: list[Chunk] = []

    with Progress(
        TextColumn("[bold blue]{task.description}"), BarColumn(), MofNCompleteColumn(),
        TimeElapsedColumn(), TextColumn("{task.fields[current]}"), console=console,
    ) as progress:
        task = progress.add_task("Indexing", total=len(files), current="")
        for rel, abs_path in files:
            progress.update(task, current=rel[-50:])
            raw, text, reason = read_text(abs_path, settings.max_file_bytes)
            if reason:
                metrics.incr(f"skipped.{reason}")
                log_event("file_skipped", path=rel, reason=reason)
                progress.advance(task)
                continue

            seen_paths.add(rel)
            file_hash = hashlib.sha256(raw).hexdigest()
            if stored_hash.get(rel) == file_hash:
                # CACHE HIT: content unchanged since last run, skip embedding.
                metrics.incr("files.cached")
                progress.advance(task)
                continue

            if rel in stored_hash:
                # File changed: remove stale chunks before adding new ones.
                collection.delete(where={"path": rel})
                metrics.incr("files.changed")
            else:
                metrics.incr("files.new")

            chunks = make_chunks(rel, text, file_hash, settings)
            buffer.extend(chunks)
            log_event("file_chunked", path=rel, chunks=len(chunks))
            if len(buffer) >= settings.embed_batch_size:
                flush(buffer, collection, embedder, settings, metrics)
            progress.advance(task)

        flush(buffer, collection, embedder, settings, metrics)

    # Files that were indexed before but are gone now (or now skipped).
    for gone in set(stored_hash) - seen_paths:
        collection.delete(where={"path": gone})
        metrics.incr("files.removed")
        log_event("file_removed", path=gone)

    metrics.counters["collection.total_chunks"] = collection.count()
    # Access tracking for LRU eviction by the cleaner (src/clean.py).
    if repo_root.parent == settings.repos_dir.resolve():  # only our clones are cleanable
        state_db.touch(settings, "repo", repo_root.name, repo_root)
    state_db.touch(settings, "collection", name, repo_root)
    log_event("index_complete", collection=name, **metrics.snapshot())
    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def print_summary(console: Console, metrics: Metrics, run_id: str) -> None:
    table = Table(title=f"Index summary  (run_id={run_id})", show_header=True)
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    for key in sorted(metrics.counters):
        table.add_row(key, str(metrics.counters[key]))
    for key, secs in metrics.timings.items():
        table.add_row(f"time.{key}", f"{secs:.1f}s")
    table.add_row("time.total", f"{metrics.elapsed():.1f}s")
    console.print(table)


def main() -> int:
    parser = argparse.ArgumentParser(description="Index a repo into Chroma.")
    parser.add_argument("repo", help="Local folder, owner/repo, or https://github.com/owner/repo")
    parser.add_argument("--reset", action="store_true", help="Drop this repo's index and rebuild from scratch")
    args = parser.parse_args()

    settings = load_settings()
    setup_logging(settings.log_file)
    run_id = new_run_id()
    console = Console()
    console.print(f"[dim]run_id={run_id}  logs -> {settings.log_file}[/]")
    log_event("run_started", command="index", target=args.repo, reset=args.reset)

    try:
        repo_root, label = resolve_repo(args.repo, settings, console)
        metrics = index_repo(repo_root, label, settings, console, reset=args.reset)
    except EmbeddingError as e:
        log_event("run_failed", level=logging.ERROR, error=str(e))
        console.print(f"[bold red]Embedding failed:[/] {e}")
        return 1

    print_summary(console, metrics, run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
