"""
Retriever (Step 3): hybrid search over an indexed repo. No LLM yet.

  vector search  (meaning)      : embed query -> nearest chunks in Chroma
  keyword search (exact tokens) : scan cloned files for identifiers/phrases
  hybrid merge                  : Reciprocal Rank Fusion + dedupe by file+lines

Run:  python -m src.retriever <owner/repo | local path> "query" [--top-k 5] [--mode hybrid]
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src import state_db
from src.config import Settings, load_settings
from src.embeddings import Embedder, EmbeddingError, get_embedder
from src.indexer import GITHUB_RE, collection_name_for, iter_candidate_files, open_chroma, read_text
from src.observability import Metrics, log_event, new_run_id, setup_logging

# Bump when ranking changes: it is part of the fix-cache key (retrieval decides
# which code the model sees, so a ranking change can change the answer).
RETRIEVER_VERSION = "hybrid-bm25-v1"

# RRF constant. 60 is the value from the original RRF paper; it stops the
# #1 result of one list from completely dominating the merged ranking.
RRF_K = 60
# Each search fetches more candidates than we show, so the merge has room to work.
CANDIDATE_MULTIPLIER = 3
# BM25 term-frequency scoring (the standard keyword-search formula):
#   K1 = how fast repeats of a term stop adding score (saturation)
#   B  = length normalization: a long chunk matches more words just by being long,
#        so its score is scaled down relative to the average chunk length.
BM25_K1 = 1.2
BM25_B = 0.75

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "when", "what", "where",
    "which", "while", "into", "are", "was", "were", "not", "but", "has", "have",
    "had", "does", "did", "doesn", "can", "cannot", "should", "would", "could",
    "will", "just", "any", "all", "some", "there", "their", "they", "then",
    "than", "also", "only", "even", "its", "use", "using", "used", "get", "how",
    "why", "who", "you", "your", "our", "out", "after", "before", "issue", "bug",
    "error", "problem", "fix", "please", "thanks", "works", "work", "working",
}


@dataclass
class Hit:
    """One search result: a line range in a file, plus how each search ranked it."""

    path: str
    start_line: int
    end_line: int
    snippet: str
    vector_rank: int | None = None
    vector_sim: float | None = None
    keyword_rank: int | None = None
    keyword_score: float | None = None
    matched_terms: list[str] = field(default_factory=list)
    score: float = 0.0  # fused RRF score

    @property
    def key(self) -> tuple[str, int, int]:
        return (self.path, self.start_line, self.end_line)


# ---------------------------------------------------------------------------
# Locate an already-indexed repo (no network: retrieval never clones/pulls)
# ---------------------------------------------------------------------------
def locate_repo(target: str, settings: Settings) -> tuple[Path, str]:
    local = Path(target).expanduser()
    if local.is_dir():
        root = local.resolve()
        return root, root.name
    m = GITHUB_RE.match(target)
    if not m:
        raise SystemExit(f"Not a folder and not a GitHub repo: {target!r}")
    label = f"{m.group(1)}__{m.group(2)}"
    root = (settings.repos_dir / label).resolve()
    if not root.is_dir():
        raise SystemExit(f"{target} is not indexed yet. Run first:  python -m src.indexer {target}")
    return root, label


def load_index_map(collection) -> dict[str, dict]:
    """path -> {"file_hash": ..., "chunks": [(start, end), ...]} for what's stored."""
    stored: dict[str, dict] = {}
    for m in collection.get(include=["metadatas"])["metadatas"]:
        entry = stored.setdefault(m["path"], {"file_hash": m["file_hash"], "chunks": []})
        entry["chunks"].append((m["start_line"], m["end_line"]))
    return stored


def first_meaningful_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


# ---------------------------------------------------------------------------
# Query term extraction (for keyword search)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Term:
    text: str
    kind: str      # "phrase" | "identifier" | "word"
    weight: float  # phrases > identifiers > plain words


PHRASE_RE = re.compile(r"""["'`]([^"'`]{3,120})["'`]""")
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")


def looks_like_identifier(tok: str) -> bool:
    return (
        "_" in tok or "." in tok
        or any(c.isdigit() for c in tok)
        or re.search(r"[a-z][A-Z]", tok) is not None   # camelCase
        or (tok.isupper() and len(tok) >= 3)            # CONSTANT
    )


def extract_terms(query: str) -> list[Term]:
    terms: dict[str, Term] = {}
    for phrase in PHRASE_RE.findall(query):
        phrase = phrase.strip()
        if phrase:
            terms[phrase.lower()] = Term(phrase, "phrase", 3.0)
    for tok in TOKEN_RE.findall(query):
        low = tok.lower()
        if low in terms:
            continue
        if looks_like_identifier(tok):
            terms[low] = Term(tok, "identifier", 2.0)
        elif len(tok) >= 3 and low not in STOPWORDS:
            terms[low] = Term(tok, "word", 1.0)
    return list(terms.values())


def term_pattern(term: Term) -> re.Pattern:
    if term.kind == "phrase":
        return re.compile(re.escape(term.text), re.IGNORECASE)
    # Whole-token match: "city" should not match inside "velocity".
    return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(term.text)}(?![A-Za-z0-9_])", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Vector search
# ---------------------------------------------------------------------------
def vector_search(collection, embedder: Embedder, query: str, n: int) -> list[Hit]:
    query_vec = embedder.embed_query(query)  # uses the "search_query: " prefix
    res = collection.query(
        query_embeddings=[query_vec], n_results=n,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for rank, (doc, meta, dist) in enumerate(
        zip(res["documents"][0], res["metadatas"][0], res["distances"][0]), start=1
    ):
        hits.append(Hit(
            path=meta["path"], start_line=meta["start_line"], end_line=meta["end_line"],
            snippet=first_meaningful_line(doc),
            vector_rank=rank,
            vector_sim=1.0 - dist,  # Chroma returns cosine *distance*; similarity = 1 - distance
        ))
    return hits


# ---------------------------------------------------------------------------
# Keyword search
# ---------------------------------------------------------------------------
def unit_for_line(line: int, chunks: list[tuple[int, int]] | None, n_lines: int, settings: Settings) -> tuple[int, int]:
    """Map a matching line to the stored chunk it belongs to, so keyword and
    vector results use the same (file, start, end) units and can be merged."""
    if chunks:
        containing = [c for c in chunks if c[0] <= line <= c[1]]
        if containing:
            # Overlapping chunks: pick the one where the line sits most centrally.
            return min(containing, key=lambda c: abs(line - (c[0] + c[1]) / 2))
    # File not indexed or changed since indexing: fall back to the same
    # window geometry the chunker uses.
    step = max(1, settings.chunk_lines - settings.chunk_overlap)
    start = ((line - 1) // step) * step + 1
    return start, min(n_lines, start + settings.chunk_lines - 1)


def keyword_search(root: Path, terms: list[Term], stored: dict, settings: Settings, metrics: Metrics, n: int) -> list[Hit]:
    if not terms:
        return []
    patterns = [(t, term_pattern(t)) for t in terms]
    file_hits: dict[str, dict[str, list[int]]] = {}  # path -> term -> matching line numbers
    file_lines: dict[str, list[str]] = {}
    fresh: dict[str, bool] = {}
    files_scanned = 0

    # Throwaway Metrics: we don't want the walker's skip counters in this run's summary.
    for rel, abs_path in iter_candidate_files(root, Metrics()):
        raw, text, reason = read_text(abs_path, settings.max_file_bytes)
        if reason:
            continue
        files_scanned += 1
        lines = text.splitlines()
        hits = {}
        for term, pat in patterns:
            nums = [i + 1 for i, line in enumerate(lines) if pat.search(line)]
            if nums:
                hits[term.text] = nums
        if not hits:
            continue
        file_hits[rel] = hits
        file_lines[rel] = lines
        info = stored.get(rel)
        fresh[rel] = info is not None and info["file_hash"] == hashlib.sha256(raw).hexdigest()
        if not fresh[rel]:
            metrics.incr("keyword.stale_or_unindexed_files")

    metrics.incr("keyword.files_scanned", files_scanned)
    if not file_hits:
        return []

    # IDF: a term found in few files is a strong signal; one found everywhere is weak.
    df = Counter(term for hits in file_hits.values() for term in hits)
    all_spans = [c for info in stored.values() for c in info["chunks"]]
    avg_len = sum(e - s + 1 for s, e in all_spans) / len(all_spans) if all_spans else settings.chunk_lines
    units: dict[tuple, dict] = {}
    for rel, hits in file_hits.items():
        chunks = stored[rel]["chunks"] if fresh[rel] else None
        for term in terms:
            nums = hits.get(term.text)
            if not nums:
                continue
            idf = math.log(1 + files_scanned / df[term.text])
            per_unit: Counter = Counter()
            first_line: dict[tuple, int] = {}
            for num in nums:
                span = unit_for_line(num, chunks, len(file_lines[rel]), settings)
                per_unit[span] += 1
                first_line.setdefault(span, num)
            for span, count in per_unit.items():
                # weight x rarity (IDF) x BM25 term frequency (saturating, length-normalized)
                length = span[1] - span[0] + 1
                tf = count * (BM25_K1 + 1) / (count + BM25_K1 * (1 - BM25_B + BM25_B * length / avg_len))
                contrib = term.weight * idf * tf
                u = units.setdefault((rel, *span), {"score": 0.0, "terms": [], "best": (0.0, span[0])})
                u["score"] += contrib
                u["terms"].append((contrib, term.text))
                if contrib > u["best"][0]:
                    u["best"] = (contrib, first_line[span])

    ranked = sorted(units.items(), key=lambda kv: kv[1]["score"], reverse=True)[:n]
    results = []
    for rank, ((rel, start, end), u) in enumerate(ranked, start=1):
        best_line = u["best"][1]
        results.append(Hit(
            path=rel, start_line=start, end_line=end,
            snippet=file_lines[rel][best_line - 1].strip(),  # show the line that matched
            keyword_rank=rank, keyword_score=u["score"],
            # strongest-contributing terms first
            matched_terms=[t for _, t in sorted(u["terms"], reverse=True)],
        ))
    return results


# ---------------------------------------------------------------------------
# Hybrid merge
# ---------------------------------------------------------------------------
def _overlap_ratio(a: Hit, b: Hit) -> float:
    overlap = min(a.end_line, b.end_line) - max(a.start_line, b.start_line) + 1
    shorter = min(a.end_line - a.start_line, b.end_line - b.start_line) + 1
    return max(0, overlap) / shorter


def fuse(vector_hits: list[Hit], keyword_hits: list[Hit], top_k: int, metrics: Metrics) -> list[Hit]:
    """Reciprocal Rank Fusion: score = sum over lists of 1 / (RRF_K + rank).

    Uses only ranks, because cosine similarity and keyword scores are on
    different scales and can't be added directly.
    """
    merged: dict[tuple, Hit] = {}
    for h in vector_hits:
        h.score += 1 / (RRF_K + h.vector_rank)
        merged[h.key] = h
    for h in keyword_hits:
        if h.key in merged:  # same chunk found by both searches
            m = merged[h.key]
            m.keyword_rank, m.keyword_score, m.matched_terms = h.keyword_rank, h.keyword_score, h.matched_terms
            m.snippet = h.snippet  # the exact matching line is the more useful snippet
        else:
            merged[h.key] = h
        merged[h.key].score += 1 / (RRF_K + h.keyword_rank)

    ranked = sorted(merged.values(), key=lambda h: h.score, reverse=True)
    # Dedupe: neighbouring chunks overlap, so drop a result that mostly covers
    # the same lines of the same file as a higher-ranked one.
    kept: list[Hit] = []
    for h in ranked:
        if any(k.path == h.path and _overlap_ratio(k, h) >= 0.5 for k in kept):
            metrics.incr("fuse.deduped")
            continue
        kept.append(h)
        if len(kept) == top_k:
            break
    return kept


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def retrieve(target: str, query: str, settings: Settings, console: Console, top_k: int = 5, mode: str = "hybrid") -> tuple[list[Hit], Metrics, list[Term]]:
    metrics = Metrics()
    root, label = locate_repo(target, settings)
    db = open_chroma(settings)
    name = collection_name_for(root, label)
    try:
        collection = db.get_collection(name)
    except Exception:
        raise SystemExit(f"No index found for {target}. Run first:  python -m src.indexer {target}")

    state_db.touch(settings, "collection", name, root)  # access tracking for LRU cleaning
    if root.parent == settings.repos_dir.resolve():
        state_db.touch(settings, "repo", root.name, root)
    n = max(1, min(top_k * CANDIDATE_MULTIPLIER, collection.count()))
    stored = load_index_map(collection)
    terms = extract_terms(query)
    log_event("retrieval_started", repo=label, mode=mode, top_k=top_k, query=query[:500],
              terms=[f"{t.kind}:{t.text}" for t in terms])

    vector_hits: list[Hit] = []
    if mode in ("hybrid", "vector"):
        t0 = time.perf_counter()
        try:
            vector_hits = vector_search(collection, get_embedder(settings), query, n)
        except EmbeddingError as e:
            # Graceful degradation: keyword results are still useful without Ollama.
            metrics.incr("vector.failed")
            log_event("vector_search_failed", level=logging.WARNING, error=str(e))
            console.print(f"[yellow]Vector search unavailable ({e}). Falling back to keyword-only.[/]")
        metrics.add_time("vector_search", time.perf_counter() - t0)
        metrics.incr("vector.candidates", len(vector_hits))

    keyword_hits: list[Hit] = []
    if mode in ("hybrid", "keyword"):
        t0 = time.perf_counter()
        keyword_hits = keyword_search(root, terms, stored, settings, metrics, n)
        metrics.add_time("keyword_search", time.perf_counter() - t0)
        metrics.incr("keyword.candidates", len(keyword_hits))

    results = fuse(vector_hits, keyword_hits, top_k, metrics)
    log_event(
        "retrieval_complete", results=[f"{h.path}:{h.start_line}-{h.end_line}" for h in results],
        **metrics.snapshot(),
    )
    return results, metrics, terms


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _truncate(s: str, width: int) -> str:
    return s if len(s) <= width else s[: width - 1] + "…"


def print_results(console: Console, results: list[Hit], terms: list[Term], metrics: Metrics, run_id: str, mode: str) -> None:
    if terms:
        console.print("[dim]Keyword terms:[/] " + ", ".join(f"{t.text} [dim]({t.kind})[/]" for t in terms))
    if metrics.counters.get("keyword.stale_or_unindexed_files"):
        console.print("[yellow]Some matching files changed since indexing; re-run the indexer for accurate line numbers.[/]")
    if not results:
        console.print("[red]No results.[/]")
        return

    table = Table(title=f"Top {len(results)} results  (mode={mode}, run_id={run_id})")
    table.add_column("#", justify="right")
    table.add_column("File")
    table.add_column("Lines", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Vector", justify="right")
    table.add_column("Keyword")
    table.add_column("Snippet", overflow="fold")
    for i, h in enumerate(results, start=1):
        vec = f"#{h.vector_rank} sim {h.vector_sim:.2f}" if h.vector_rank else "-"
        kw = f"#{h.keyword_rank} {', '.join(h.matched_terms[:3])}" if h.keyword_rank else "-"
        table.add_row(str(i), h.path, f"{h.start_line}-{h.end_line}", f"{h.score:.4f}", vec, kw, _truncate(h.snippet, 70))
    console.print(table)
    t = metrics.timings
    console.print(f"[dim]vector {t.get('vector_search', 0):.2f}s | keyword {t.get('keyword_search', 0):.2f}s | total {metrics.elapsed():.2f}s[/]")


def main() -> int:
    parser = argparse.ArgumentParser(description="Hybrid search over an indexed repo.")
    parser.add_argument("repo", help="owner/repo (already indexed) or local folder")
    parser.add_argument("query", help="Issue title + body, or any search text")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--mode", choices=["hybrid", "vector", "keyword"], default="hybrid",
                        help="Compare searches: vector-only, keyword-only, or both merged")
    args = parser.parse_args()

    settings = load_settings()
    setup_logging(settings.log_file)
    run_id = new_run_id()
    console = Console()
    log_event("run_started", command="retrieve", target=args.repo, mode=args.mode)

    results, metrics, terms = retrieve(args.repo, args.query, settings, console, args.top_k, args.mode)
    print_results(console, results, terms, metrics, run_id, args.mode)
    return 0


if __name__ == "__main__":
    sys.exit(main())
