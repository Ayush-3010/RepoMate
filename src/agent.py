"""
Agent: issue -> fresh code + index -> (fix cache) -> hybrid retrieval -> LLM fix suggestion
       -> symptom check (one corrected retry) -> cache -> chat.

Read-only: it never edits files and never creates a PR.

Run:  python -m src.agent <owner/repo> <issue_number> [--top-k 5] [--no-cache] [--no-chat]
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule

from src.chat import ChatSession, run_chat, stream_answer
from src.config import Settings, load_settings
from src.embeddings import EmbeddingError
from src.fix_cache import FixCache, repo_commit
from src.github_client import GitHubClientError, IssueInfo, build_client, fetch_issue
from src.indexer import CHUNKER_VERSION, index_fingerprint, index_repo, resolve_repo
from src.llm import LLM, GenerationStats, get_llm
from src.observability import log_event, new_run_id, setup_logging
from src.prompts import PROMPT_VERSION, PromptReport, build_messages, correction_message, estimate_tokens
from src.retriever import RETRIEVER_VERSION, Hit, print_results, retrieve
from src.validation import DOC_SUFFIXES, FocusCheck, check_line_refs, check_symptom_focus, focus_lines

# Rough CPU speed measured on this machine, only used for the wait estimate.
PROMPT_TOKENS_PER_S = 45


@dataclass
class AgentContext:
    """Everything the fix pipeline needs, created once per run."""

    repo: str
    settings: Settings
    console: Console
    llm: LLM
    cache: FixCache
    run_dir: Path
    run_id: str
    top_k: int
    use_cache: bool
    repo_root: Path | None = None
    indexed_commit: str | None = None  # commit this session last indexed (None: not yet, or not a clean git checkout)


@dataclass
class FixResult:
    issue: IssueInfo
    hits: list[Hit]
    answer: str
    from_cache: bool


def refresh_repo(ctx: AgentContext) -> bool:
    """Pull the latest code, then re-index only if the commit changed since this session indexed it.

    Runs for the first issue AND for every /issue switch, so a switch never works
    on stale code. Re-indexing is cheap anyway (per-file hash cache), but when
    the commit is unchanged we skip even opening Chroma and hashing every file.
    """
    console, settings = ctx.console, ctx.settings
    try:
        repo_root, label = resolve_repo(ctx.repo, settings, console)  # clone, or git pull --ff-only
    except SystemExit as e:  # e.g. the clone failed: report it instead of ending a chat session
        console.print(f"[red]{e}[/]")
        return False
    ctx.repo_root = repo_root
    commit, _ = repo_commit(repo_root)
    if commit is not None and commit == ctx.indexed_commit:
        console.print(f"[dim]Code unchanged since this session indexed it (commit {commit[:7]}): index is up to date.[/]")
        log_event("index_skipped", reason="commit_unchanged", commit_sha=commit[:12])
        return True
    try:
        index_repo(repo_root, label, settings, console)
        ctx.indexed_commit = commit
    except EmbeddingError as e:
        log_event("index_refresh_failed", level=logging.WARNING, error=str(e))
        console.print(f"[yellow]Index refresh failed ({e}); using the existing index.[/]")
    return True


def ask_model(ctx: AgentContext, issue: IssueInfo, messages: list[dict], report: PromptReport,
              attempt: int) -> tuple[str, GenerationStats] | None:
    """One streamed answer, plus output checks and logging. None if the call failed."""
    console = ctx.console
    eta = report.estimated_prompt_tokens / PROMPT_TOKENS_PER_S + 10
    console.print(Rule(f"Fix suggestion from {ctx.llm.model}" if attempt == 1 else f"Corrected fix suggestion (attempt {attempt})"))
    answer, failure, interrupted = stream_answer(
        ctx.llm, messages, console, f"Model is reading the prompt (about {eta:.0f}s on CPU before the first word)..."
    )
    if interrupted and not failure:
        failure = "Stopped by user before the fix suggestion finished."
    suffix = "" if attempt == 1 else f"_attempt{attempt}"
    (ctx.run_dir / f"response_issue{issue.number}{suffix}.md").write_text(answer or "(no answer)", encoding="utf-8")
    stats = ctx.llm.last_stats

    if failure:
        log_event("llm_failed", level=logging.ERROR, error=failure, partial_chars=len(answer), attempt=attempt)
        if attempt == 1:
            console.print(Panel(
                f"{failure}\n\nFallback: start your investigation with the retrieved files listed above.\n"
                "Check that Ollama is running (ollama list), then try again.",
                title="No AI answer", border_style="red",
            ))
        else:
            console.print(f"[yellow]Attempt {attempt} failed ({failure}); keeping the first answer.[/]")
        return None

    bad_refs = check_line_refs(answer, ctx.repo_root)
    if bad_refs:
        console.print(f"[yellow]Warning: the answer cites locations that don't exist: {', '.join(bad_refs)}[/]")
    if stats.truncated:
        console.print("[yellow]Warning: the answer hit the output-token limit and may be cut off.[/]")
    log_event(
        "llm_complete", issue=issue.number, attempt=attempt, model=stats.model,
        latency_s=round(stats.total_s, 1), time_to_first_token_s=round(stats.time_to_first_token_s, 1),
        prompt_tokens_est=report.estimated_prompt_tokens, prompt_tokens_actual=stats.prompt_tokens,
        output_tokens=stats.output_tokens, total_tokens=stats.prompt_tokens + stats.output_tokens,
        prompt_chars=sum(len(m["content"]) for m in messages), response_chars=len(answer),
        chunks_used=report.chunks_used, chunks_dropped=report.chunks_dropped,
        truncated=stats.truncated, bad_line_refs=bad_refs,
    )
    console.print(Rule())
    console.print(
        f"[dim]model={stats.model} | first token {stats.time_to_first_token_s:.0f}s | total {stats.total_s:.0f}s | "
        f"tokens: prompt {stats.prompt_tokens} (est {report.estimated_prompt_tokens}) + answer {stats.output_tokens} "
        f"= {stats.prompt_tokens + stats.output_tokens}[/]"
    )
    return answer, stats


def report_check(ctx: AgentContext, issue: IssueInfo, check: FocusCheck, attempt: int) -> None:
    log_event("fix_validation", issue_number=issue.number, attempt=attempt, status=check.status,
              focus_terms=check.terms, on_focus=check.on_focus, off_focus=check.off_focus)
    terms = ", ".join(check.terms)
    if check.status == "ok":
        ctx.console.print(f"[green]Symptom check passed:[/] {', '.join(check.on_focus)} mentions the symptom ({terms}).")
    elif check.status == "off_focus":
        ctx.console.print(f"[yellow]Symptom check failed:[/] {', '.join(check.off_focus)} doesn't mention the symptom "
                          f"({terms}), so this change is probably for a different bug.")
    elif check.status == "no_fix_lines":
        ctx.console.print("[yellow]Symptom check failed: the Suggested fix names no path:line to change.[/]")
    else:
        ctx.console.print("[dim]Symptom check skipped: the issue title has no specific words to check against.[/]")


def generate_fix(ctx: AgentContext, issue_number: int) -> FixResult | None:
    """The whole fix pipeline for one issue. Used for the first issue AND for /issue N in chat."""
    console, settings = ctx.console, ctx.settings

    # 1. Fetch the issue ------------------------------------------------------
    try:
        issue = fetch_issue(build_client(), ctx.repo, issue_number)
    except GitHubClientError as e:
        console.print(f"[bold red]GitHub:[/] {e}")
        return None
    console.print(Panel(f"[bold]#{issue.number} {issue.title}[/]\n{issue.url}", title="Issue"))
    if issue.is_pull_request:
        console.print("[yellow]Note: this number is a pull request, not an issue.[/]")

    # 2. Fresh code + index (git pull; re-index only if the commit changed) ----
    if not refresh_repo(ctx):
        return None
    repo_root = ctx.repo_root

    # 3. Fix cache --------------------------------------------------------------
    commit, why_not = repo_commit(repo_root)
    # Besides repo/issue/commit/model, the answer depends on the prompt, the ranking and
    # the index (chunking + embedding model decide which code the model sees): all in the key.
    version = f"{PROMPT_VERSION}|{RETRIEVER_VERSION}|{index_fingerprint(settings)}"
    key = None
    if commit is None:
        console.print(f"[dim]Fix cache skipped: {why_not}.[/]")
        log_event("cache_skipped", reason=why_not)
    else:
        key = FixCache.make_key(ctx.repo, issue.number, issue.updated_at, commit, ctx.llm.model, version)
        # Debuggability: every input of the cache key, so key mix-ups can be ruled out from the log.
        log_event("fix_cache_key", key=key[:16], repo=ctx.repo, issue_number=issue.number,
                  issue_updated_at=issue.updated_at, commit_sha=commit[:12], model=ctx.llm.model, version=version)
        console.print(f"[dim]cache key {key[:12]} = repo {ctx.repo} | issue #{issue.number} | "
                      f"updated {issue.updated_at} | commit {commit[:7]} | {ctx.llm.model} | "
                      f"{PROMPT_VERSION} | {RETRIEVER_VERSION} | chunker {CHUNKER_VERSION}[/]")
        if ctx.use_cache:
            cached = ctx.cache.get(key)
            if cached:
                stats = ctx.cache.stats()
                console.print(Rule(f"Cached fix suggestion (no LLM call) | age {cached.age_s / 3600:.1f}h | "
                                   f"hit ratio {stats['hit_ratio']:.0%}"))
                console.print(cached.answer, markup=False, highlight=False)
                console.print(Rule())
                return FixResult(issue, cached.hits, cached.answer, from_cache=True)
        else:
            console.print("[dim]--no-cache: regenerating (a new answer that passes the checks replaces the cached one).[/]")

    # 4. Hybrid retrieval, using the issue text as the query -----------------
    query = f"{issue.title}\n\n{issue.body}"
    hits, metrics, terms = retrieve(ctx.repo, query, settings, console, top_k=ctx.top_k)
    # A fix changes code. Docs (README...) describe the whole app, so they look similar to
    # every issue and can outrank the buggy function: list them after code. The sort is
    # stable, so the hybrid ranking is kept inside each group; docs stay in the context.
    hits.sort(key=lambda h: Path(h.path).suffix.lower() in DOC_SUFFIXES)
    print_results(console, hits, terms, metrics, ctx.run_id, "hybrid (docs after code)")
    if not hits:
        console.print("[red]Nothing relevant was retrieved; not calling the LLM.[/]")
        return None

    # 5. Build the prompt within the token budget -----------------------------
    messages, report = build_messages(issue, hits, repo_root, settings)
    (ctx.run_dir / f"prompt_issue{issue.number}.md").write_text(
        "\n\n".join(f"===== {m['role'].upper()} =====\n{m['content']}" for m in messages), encoding="utf-8"
    )
    # Debuggability: exactly which issue, query and code go to the LLM.
    log_event("fix_prompt", issue_number=issue.number, issue_title=issue.title, issue_body=issue.body[:500],
              retrieval_query=query[:500], chunks_used=report.chunks_used)
    console.print(
        f"[dim]Context: {len(report.chunks_used)} chunks used, {len(report.chunks_dropped)} dropped (cap/budget) | "
        f"~{report.estimated_prompt_tokens} prompt tokens of {settings.llm_num_ctx} "
        f"(answer reserve {settings.llm_max_output_tokens})[/]"
    )

    # 6. First answer + symptom check --------------------------------------------
    first = ask_model(ctx, issue, messages, report, attempt=1)
    if first is None:
        return None
    answer, stats = first
    check = check_symptom_focus(answer, issue, repo_root)
    report_check(ctx, issue, check, attempt=1)

    # 7. One corrected retry when the fix changes code unrelated to the symptom ---
    if check.status == "off_focus":
        candidates = focus_lines(hits[: settings.max_context_chunks], repo_root, check.terms)
        correction = correction_message(issue, check.off_focus, check.terms, candidates)
        console.print("[yellow]Asking the model once more, with a correction...[/]")
        log_event("fix_retry", issue_number=issue.number, off_focus=check.off_focus, candidates=candidates)
        # Same prompt, rebuilt with room for the two extra messages, then: your answer + why it's wrong.
        retry_msgs, retry_report = build_messages(
            issue, hits, repo_root, settings, reserve_tokens=estimate_tokens(answer) + estimate_tokens(correction) + 20)
        retry_msgs += [{"role": "assistant", "content": answer}, {"role": "user", "content": correction}]
        (ctx.run_dir / f"prompt_issue{issue.number}_attempt2.md").write_text(
            "\n\n".join(f"===== {m['role'].upper()} =====\n{m['content']}" for m in retry_msgs), encoding="utf-8"
        )
        second = ask_model(ctx, issue, retry_msgs, retry_report, attempt=2)
        if second is not None:
            answer, stats = second
            check = check_symptom_focus(answer, issue, repo_root)
            report_check(ctx, issue, check, attempt=2)

    # 8. Cache only complete answers that passed the symptom check -------------
    if key and check.cacheable and not stats.truncated:
        ctx.cache.put(key, repo=ctx.repo, issue_number=issue.number, issue_updated_at=issue.updated_at,
                      commit_sha=commit, model=ctx.llm.model, prompt_version=version,
                      answer=answer, hits=hits)
        console.print(f"[dim]Saved to the fix cache (key {key[:12]}).[/]")
    elif key:
        why = "the answer was cut off" if stats.truncated else "the answer did not pass the symptom check"
        console.print(f"[yellow]Not cached: {why}. The next run will ask the model again.[/]")
        log_event("cache_put_skipped", key=key[:12], reason=why, check_status=check.status)
    return FixResult(issue, hits, answer, from_cache=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Suggest a fix for a GitHub issue (no edits, no PR).")
    parser.add_argument("repo", help="owner/repo, e.g. Ayush-3010/Weather-App")
    parser.add_argument("issue", type=int, help="Issue number")
    parser.add_argument("--top-k", type=int, default=5, help="Chunks to retrieve (the prompt uses at most MAX_CONTEXT_CHUNKS)")
    parser.add_argument("--no-cache", action="store_true", help="Ignore the fix cache and regenerate")
    parser.add_argument("--no-chat", action="store_true", help="Exit after the fix suggestion")
    args = parser.parse_args()

    settings = load_settings()
    setup_logging(settings.log_file)
    run_id = new_run_id()
    run_dir = settings.log_file.parent / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    console = Console()
    console.print(f"[dim]run_id={run_id}  artifacts -> {run_dir}[/]")
    log_event("run_started", command="agent", repo=args.repo, issue=args.issue, no_cache=args.no_cache)

    ctx = AgentContext(repo=args.repo, settings=settings, console=console, llm=get_llm(settings),
                       cache=FixCache(settings), run_dir=run_dir, run_id=run_id,
                       top_k=args.top_k, use_cache=not args.no_cache)
    start = time.perf_counter()
    exit_code = 1
    try:
        result = generate_fix(ctx, args.issue)
        if result is None:
            return 1
        console.print("[bold green]No files were changed and no PR was created.[/]")
        exit_code = 0

        if not args.no_chat:
            session = ChatSession(
                target=args.repo, repo_root=ctx.repo_root, issue=result.issue, fix_answer=result.answer,
                initial_hits=result.hits, llm=ctx.llm, settings=settings, console=console, run_dir=run_dir,
            )
            # Dependency injection: chat gets the pipeline as a callback for /issue N.
            run_chat(session, console, on_issue=lambda n: generate_fix(ctx, n))
        return exit_code
    finally:
        # Per-run token accounting, logged on every exit path.
        usage = ctx.llm.usage.as_dict()
        log_event("run_complete", exit_code=exit_code, duration_s=round(time.perf_counter() - start, 1),
                  **usage, fix_cache=ctx.cache.stats())
        console.print(
            f"[dim]Run tokens: prompt {usage['prompt_tokens']} + output {usage['output_tokens']} = "
            f"{usage['total_tokens']} across {usage['llm_calls']} LLM call(s)[/]"
        )


if __name__ == "__main__":
    sys.exit(main())
