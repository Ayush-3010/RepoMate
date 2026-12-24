"""
Cleaner (backlog item 4): free disk used by clones, indexes, logs and the fix cache.

Safe by default: without --yes it is a DRY RUN that only shows what would go.

  TTL rule  --older-than D : anything not used for D days
  LRU rule  --max-size MB  : if clones + indexes + run logs exceed MB, delete least-recently-used first
  Always    : fix-cache entries past their TTL
  Targeted  --fix-issue OWNER/REPO#N : every cached fix for one issue (e.g. a wrong answer)

Run:  python -m src.clean [--targets repos,chroma,logs,fixes] [--older-than DAYS] [--max-size MB] [--yes]
      python -m src.clean --fix-issue Ayush-3010/Weather-App#2 [--yes]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import stat
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src import state_db
from src.config import Settings, load_settings
from src.fix_cache import FixCache
from src.observability import LOGGER_NAME, log_event, new_run_id, setup_logging

ALL_TARGETS = ("repos", "chroma", "logs", "fixes")


@dataclass
class Item:
    kind: str            # repo | collection | run | fix
    name: str
    size: int            # bytes
    last_used: float     # unix time
    estimated: bool      # True when size or last_used is a best guess
    path: Path | None = None
    reason: str = ""     # why it is selected for deletion ("" = kept)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return str(n)


def ago(ts: float) -> str:
    days = (time.time() - ts) / 86400
    return f"{days * 24:.1f}h ago" if days < 1 else f"{days:.1f}d ago"


def is_inside(path: Path, parent: Path) -> bool:
    """Guard rail: only ever delete inside the folder we expect."""
    try:
        path.resolve().relative_to(parent.resolve())
        return path.resolve() != parent.resolve()
    except ValueError:
        return False


def _force_remove_readonly(func, path, _exc):
    # Git marks object files read-only; Windows refuses to delete those.
    os.chmod(path, stat.S_IWRITE)
    func(path)


def open_chroma_if_exists(settings: Settings):
    if not settings.chroma_dir.exists():
        return None
    from src.indexer import open_chroma
    return open_chroma(settings)


# ---------------------------------------------------------------------------
# Inventory: everything the cleaner could delete
# ---------------------------------------------------------------------------
def inventory(settings: Settings, targets: set[str]) -> list[Item]:
    items: list[Item] = []

    if "repos" in targets and settings.repos_dir.exists():
        used = state_db.last_used(settings, "repo")
        for d in sorted(p for p in settings.repos_dir.iterdir() if p.is_dir()):
            known = d.name in used
            items.append(Item("repo", d.name, dir_size(d), used.get(d.name, d.stat().st_mtime), not known, d))

    if "chroma" in targets:
        db = open_chroma_if_exists(settings)
        if db is not None:
            used = state_db.last_used(settings, "collection")
            cols = [db.get_collection(c.name if hasattr(c, "name") else c) for c in db.list_collections()]
            counts = {c.name: c.count() for c in cols}
            total_records = sum(counts.values()) or 1
            total_bytes = dir_size(settings.chroma_dir)
            for c in cols:
                # Chroma keeps all collections in shared files, so a collection's size is
                # estimated as its share of records.
                size = int(total_bytes * counts[c.name] / total_records)
                root = Path((c.metadata or {}).get("repo_root", ""))
                fallback = root.stat().st_mtime if str(root) and root.exists() else settings.chroma_dir.stat().st_mtime
                items.append(Item("collection", c.name, size, used.get(c.name, fallback), True, None))

    if "logs" in targets:
        runs = settings.log_file.parent / "runs"
        if runs.exists():
            for d in sorted(p for p in runs.iterdir() if p.is_dir()):
                items.append(Item("run", d.name, dir_size(d), d.stat().st_mtime, False, d))
    return items


def select(items: list[Item], older_than_days: float | None, max_size_mb: float | None) -> None:
    """Mark items for deletion: first TTL (age), then LRU until under the size budget."""
    now = time.time()
    if older_than_days is not None:
        for it in items:
            if now - it.last_used > older_than_days * 86400:
                it.reason = f"unused > {older_than_days:g}d"
    if max_size_mb is not None:
        budget = max_size_mb * 1024 * 1024
        kept = sorted((it for it in items if not it.reason), key=lambda it: it.last_used)  # oldest first
        total = sum(it.size for it in kept)
        for it in kept:
            if total <= budget:
                break
            it.reason = f"LRU: over {max_size_mb:g} MB"
            total -= it.size


def trim_log(log_file: Path, cutoff: float, dry_run: bool) -> tuple[int, int]:
    """Log retention: drop JSON lines older than cutoff. Returns (lines_removed, bytes_freed)."""
    if not log_file.exists():
        return 0, 0
    keep, removed, freed = [], 0, 0
    for line in log_file.read_text(encoding="utf-8").splitlines(keepends=True):
        try:
            ts = datetime.fromisoformat(json.loads(line)["ts"]).timestamp()
        except (ValueError, KeyError, TypeError):
            ts = None  # unparsable: keep it
        if ts is not None and ts < cutoff:
            removed += 1
            freed += len(line.encode("utf-8"))
        else:
            keep.append(line)
    if removed and not dry_run:
        tmp = log_file.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(keep), encoding="utf-8")
        os.replace(tmp, log_file)  # atomic swap: readers see the old or the new file, never half of one
    return removed, freed


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------
def delete(item: Item, settings: Settings) -> str | None:
    """Returns an error message, or None on success."""
    try:
        if item.kind == "repo":
            if not is_inside(item.path, settings.repos_dir):
                return "refused: outside workspace/repos"
            shutil.rmtree(item.path, onexc=_force_remove_readonly)
            state_db.forget(settings, "repo", item.name)
        elif item.kind == "run":
            if not is_inside(item.path, settings.log_file.parent / "runs"):
                return "refused: outside logs/runs"
            shutil.rmtree(item.path, onexc=_force_remove_readonly)
        elif item.kind == "collection":
            open_chroma_if_exists(settings).delete_collection(item.name)
            state_db.forget(settings, "collection", item.name)
    except Exception as e:  # report and continue with the other items
        return f"{type(e).__name__}: {e}"
    return None


FIX_ISSUE_RE = re.compile(r"^([\w.-]+/[\w.-]+)#(\d+)$")


def clean_fix_issue(spec: str, settings: Settings, console: Console, dry_run: bool) -> int:
    """--fix-issue OWNER/REPO#N: show (dry run) or delete every cached fix for one issue."""
    m = FIX_ISSUE_RE.match(spec)
    if not m:
        console.print(f"[red]--fix-issue must look like OWNER/REPO#N, e.g. Ayush-3010/Weather-App#2 (got {spec!r})[/]")
        return 2
    repo, number = m.group(1), int(m.group(2))
    rows = FixCache(settings).invalidate(repo, number, dry_run=True)
    table = Table(title=f"{'DRY RUN: ' if dry_run else ''}Cached fixes for {repo}#{number}")
    for col in ("Key", "Prompt version", "Commit", "Created", "Size", "Action"):
        table.add_column(col)
    for r in rows:
        table.add_row(r["cache_key"][:12], r["prompt_version"].split("|")[0], r["commit_sha"][:7], ago(r["created_at"]),
                      human(r["size"]), f"[red]{'would delete' if dry_run else 'delete'}[/] (--fix-issue)")
    console.print(table)
    if not rows:
        console.print("Nothing cached for this issue.")
        return 0
    if dry_run:
        console.print("[bold yellow]Dry run: nothing was deleted.[/] Re-run the same command with --yes to delete.")
        log_event("clean_planned", fix_issue=spec, fixes=len(rows))
        return 0
    FixCache(settings).invalidate(repo, number, dry_run=False)
    log_event("clean_done", fix_issue=spec, fixes=len(rows))
    console.print(f"[green]Deleted {len(rows)} cached fix(es) for {repo}#{number}.[/]")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean clones, indexes, logs and the fix cache (dry run by default).")
    parser.add_argument("--targets", default=",".join(ALL_TARGETS), help="Comma list of: repos,chroma,logs,fixes")
    parser.add_argument("--older-than", type=float, metavar="DAYS", help="Delete items not used for DAYS days (TTL)")
    parser.add_argument("--max-size", type=float, metavar="MB", help="Keep total size under MB, evicting least recently used (LRU)")
    parser.add_argument("--fix-issue", metavar="OWNER/REPO#N", help="Only the cached fixes of one issue, any age")
    parser.add_argument("--yes", action="store_true", help="Actually delete (without it: dry run)")
    args = parser.parse_args()

    if args.fix_issue:
        settings = load_settings()
        setup_logging(settings.log_file)
        new_run_id()
        log_event("run_started", command="clean", fix_issue=args.fix_issue, dry_run=not args.yes)
        return clean_fix_issue(args.fix_issue, settings, Console(), dry_run=not args.yes)

    targets = {t.strip() for t in args.targets.split(",") if t.strip()}
    unknown = targets - set(ALL_TARGETS)
    if unknown:
        print(f"Unknown targets: {', '.join(sorted(unknown))}. Choose from: {', '.join(ALL_TARGETS)}")
        return 2

    settings = load_settings()
    setup_logging(settings.log_file)
    run_id = new_run_id()
    console = Console()
    dry_run = not args.yes
    log_event("run_started", command="clean", targets=sorted(targets), older_than=args.older_than,
              max_size=args.max_size, dry_run=dry_run)

    items = inventory(settings, targets)
    select(items, args.older_than, args.max_size)

    # Fix cache: TTL-expired entries (and older than --older-than).
    fixes: list[dict] = []
    if "fixes" in targets:
        older_s = args.older_than * 86400 if args.older_than is not None else None
        fixes = FixCache(settings).purge(older_s, dry_run=True)

    # Log retention for the main JSON log.
    log_trim = (0, 0)
    if "logs" in targets and args.older_than is not None:
        log_trim = trim_log(settings.log_file, time.time() - args.older_than * 86400, dry_run=True)

    # ---- Report ------------------------------------------------------------
    table = Table(title=f"{'DRY RUN: ' if dry_run else ''}RepoMate storage  (run_id={run_id})")
    for col in ("Kind", "Name", "Size", "Last used", "Action"):
        table.add_column(col)
    for it in sorted(items, key=lambda i: (i.kind, i.last_used)):
        size = ("~" if it.kind == "collection" else "") + human(it.size)
        used = ("~" if it.estimated else "") + ago(it.last_used)
        action = (f"[red]{'would delete' if dry_run else 'delete'}[/] ({it.reason})" if it.reason else "keep")
        table.add_row(it.kind, it.name, size, used, action)
    for f in fixes:
        table.add_row("fix", f"{f['repo']}#{f['issue_number']}", human(f["size"]), ago(f["last_accessed_at"]),
                      f"[red]{'would delete' if dry_run else 'delete'}[/] (TTL expired)")
    if log_trim[0]:
        table.add_row("log", settings.log_file.name, human(log_trim[1]), "-",
                      f"[red]{'would trim' if dry_run else 'trim'}[/] {log_trim[0]} old lines")
    console.print(table)

    selected = [it for it in items if it.reason]
    to_free = sum(it.size for it in selected) + sum(f["size"] for f in fixes) + log_trim[1]
    total = sum(it.size for it in items)
    console.print(f"Total tracked: {human(total)} | selected: {len(selected) + len(fixes) + (1 if log_trim[0] else 0)} "
                  f"item(s), ~{human(to_free)}")

    if dry_run:
        console.print("[bold yellow]Dry run: nothing was deleted.[/] Re-run the same command with --yes to delete.")
        log_event("clean_planned", selected=[f"{i.kind}:{i.name}" for i in selected], fixes=len(fixes),
                  log_lines=log_trim[0], bytes=to_free)
        return 0

    # ---- Delete --------------------------------------------------------------
    deleted, errors = [], []
    for it in selected:
        err = delete(it, settings)
        (errors if err else deleted).append(f"{it.kind}:{it.name}" + (f" -> {err}" if err else ""))
    if fixes:
        FixCache(settings).purge(args.older_than * 86400 if args.older_than is not None else None, dry_run=False)
    if log_trim[0]:
        # Our own log handler keeps the file open, and Windows can't replace an open
        # file: close it, trim, then reopen.
        logger = logging.getLogger(LOGGER_NAME)
        for h in list(logger.handlers):
            h.close()
            logger.removeHandler(h)
        try:
            trim_log(settings.log_file, time.time() - args.older_than * 86400, dry_run=False)
        except OSError as e:  # e.g. another RepoMate run has the log open
            errors.append(f"log trim -> {e}")
        setup_logging(settings.log_file)

    log_event("clean_done", deleted=deleted, errors=errors, fixes=len(fixes), log_lines=log_trim[0], bytes=to_free)
    console.print(f"[green]Deleted {len(deleted)} item(s), {len(fixes)} cached fix(es), "
                  f"{log_trim[0]} log line(s).[/]")
    if any(i.kind == "collection" for i in selected):
        console.print("[dim]Note: Chroma frees index files now; its SQLite file may not shrink on disk until compacted.[/]")
    for e in errors:
        console.print(f"[red]Failed:[/] {e}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
