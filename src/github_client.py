"""
GitHub client for RepoMate.

Responsibility: talk to the GitHub API and return plain Python data.
Every call goes through resilience.call_with_retry (one retry layer: PyGithub's
own retries are switched off to avoid retry amplification).

CLI (manual testing):
  python -m src.github_client owner/repo 12                       # show one issue
  python -m src.github_client owner/repo --list [--label bug] [--limit 20]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from dotenv import load_dotenv
from github import Auth, Github, GithubException
from github.GithubException import BadCredentialsException, UnknownObjectException
from rich.console import Console
from rich.table import Table

from src.observability import log_event
from src.resilience import RetryWaitTooLong, call_with_retry

# Seconds to wait for a single HTTP request before giving up (TIMEOUT).
REQUEST_TIMEOUT_SECONDS = 15
# Retries for transient failures, done by resilience.call_with_retry.
MAX_RETRIES = 3

DEFAULT_LIST_LIMIT = 20
MAX_LIST_LIMIT = 100   # also GitHub's maximum page size
MAX_LIST_PAGES = 10    # bounded work: PR-heavy repos can't trigger endless paging


@dataclass(frozen=True)
class IssueInfo:
    """The parts of an issue RepoMate cares about, decoupled from PyGithub."""

    repo: str
    number: int
    title: str
    body: str
    state: str
    labels: list[str] = field(default_factory=list)
    url: str = ""
    is_pull_request: bool = False
    # Changes whenever the issue is edited or commented on (part of the fix-cache key).
    updated_at: str = ""


@dataclass(frozen=True)
class IssueSummary:
    """One row of an issue list (no body: lists stay small and fast)."""

    number: int
    title: str
    labels: list[str]
    created_at: datetime
    comments: int
    url: str

    @property
    def age_days(self) -> int:
        return (datetime.now(timezone.utc) - self.created_at).days


class GitHubClientError(Exception):
    """One error type for callers, whatever went wrong underneath."""


def _load_token() -> str:
    """Read GITHUB_TOKEN from .env or the environment; never hardcoded."""
    load_dotenv()
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if not token:
        raise GitHubClientError(
            "GITHUB_TOKEN is missing. Add it to .env (which is git-ignored)."
        )
    return token


def build_client(per_page: int = 30) -> Github:
    """Authenticated client with a per-request timeout.

    retry=None: PyGithub's built-in retries are OFF. Retries happen in exactly
    one layer (resilience.call_with_retry); stacking both would multiply attempts.
    """
    return Github(
        auth=Auth.Token(_load_token()),
        timeout=REQUEST_TIMEOUT_SECONDS,
        retry=None,
        per_page=per_page,
    )


def rate_limit_status(client: Github) -> tuple[int, int]:
    """(remaining, limit) from the last response's headers: costs no extra request."""
    rate = client.current_rate_limits.rate
    return rate.remaining, rate.limit


def _translate(e: Exception, what: str) -> GitHubClientError:
    """Turn library errors into one readable error type."""
    if isinstance(e, RetryWaitTooLong):
        return GitHubClientError(str(e))
    if isinstance(e, BadCredentialsException):
        return GitHubClientError("GitHub rejected the token (401). Check GITHUB_TOKEN.")
    if isinstance(e, UnknownObjectException):
        return GitHubClientError(
            f"Not found (404): {what}. Check spelling, or the token may lack access to a private repo."
        )
    if isinstance(e, GithubException):
        return GitHubClientError(f"GitHub API error {e.status} for {what}: {e.data}")
    return GitHubClientError(f"Could not reach GitHub for {what} ({type(e).__name__}).")


def fetch_issue(client: Github, repo_full_name: str, number: int) -> IssueInfo:
    """Fetch one issue, e.g. fetch_issue(client, "psf/requests", 6000)."""
    try:
        # GETs are idempotent, so retrying them is always safe.
        issue = call_with_retry(
            lambda: client.get_repo(repo_full_name).get_issue(number),
            max_retries=MAX_RETRIES, op="github_get_issue",
        )
    except Exception as e:
        raise _translate(e, f"{repo_full_name}#{number}") from e

    return IssueInfo(
        repo=repo_full_name,
        number=issue.number,
        title=issue.title,
        body=issue.body or "",  # body is None when the issue has no description
        state=issue.state,
        labels=[label.name for label in issue.labels],
        url=issue.html_url,
        # GitHub's API treats every PR as an issue too; flag it so we can warn.
        is_pull_request=issue.pull_request is not None,
        updated_at=issue.updated_at.isoformat() if issue.updated_at else "",
    )


def list_open_issues(repo_full_name: str, label: str | None = None, limit: int = DEFAULT_LIST_LIMIT) -> list[IssueSummary]:
    """Open issues (pull requests excluded), newest first, at most `limit`."""
    limit = max(1, min(limit, MAX_LIST_LIMIT))  # input validation: clamp instead of failing
    client = build_client(per_page=limit)       # page size = limit, so usually 1 request
    t0 = time.perf_counter()
    try:
        repo = call_with_retry(lambda: client.get_repo(repo_full_name), max_retries=MAX_RETRIES, op="github_get_repo")
        kwargs = {"state": "open", "sort": "created", "direction": "desc"}
        if label:
            kwargs["labels"] = [label]
        paginated = repo.get_issues(**kwargs)  # lazy: no request yet

        results: list[IssueSummary] = []
        prs_skipped = pages = 0
        while len(results) < limit and pages < MAX_LIST_PAGES:
            # One page = one HTTP request, retried on its own.
            page_items = call_with_retry(lambda p=pages: list(paginated.get_page(p)),
                                         max_retries=MAX_RETRIES, op="github_list_issues_page")
            pages += 1
            for it in page_items:
                if it.pull_request is not None:  # GitHub returns PRs from the issues endpoint
                    prs_skipped += 1
                    continue
                # Everything below is already in the list response: no extra request per issue.
                results.append(IssueSummary(
                    number=it.number, title=it.title, labels=[lb.name for lb in it.labels],
                    created_at=it.created_at, comments=it.comments, url=it.html_url,
                ))
                if len(results) == limit:
                    break
            if len(page_items) < limit:  # short page = last page
                break
    except Exception as e:
        log_event("list_issues_failed", repo=repo_full_name, label=label, error=str(e)[:300])
        raise _translate(e, repo_full_name) from e

    log_event(
        "list_issues", repo=repo_full_name, label=label, limit=limit, count=len(results),
        prs_skipped=prs_skipped, pages=pages, latency_ms=round((time.perf_counter() - t0) * 1000),
        rate_limit_remaining=rate_limit_status(client)[0],
    )
    return results


def print_issue_table(console: Console, repo: str, issues: list[IssueSummary], label: str | None = None,
                      current: int | None = None) -> None:
    title = f"Open issues in {repo}" + (f" (label: {label})" if label else "") + f"  [{len(issues)}]"
    if not issues:
        console.print(f"[dim]{title}: none found.[/]")
        return
    table = Table(title=title)
    table.add_column("#", justify="right")
    table.add_column("Title", max_width=60, overflow="ellipsis", no_wrap=True)
    table.add_column("Labels")
    table.add_column("Age (days)", justify="right")
    table.add_column("Comments", justify="right")
    for i in issues:
        marker = " ←" if i.number == current else ""
        table.add_row(f"{i.number}{marker}", i.title, ", ".join(i.labels) or "-", str(i.age_days), str(i.comments))
    console.print(table)


# ---------------------------------------------------------------------------
# Manual test entry point
# ---------------------------------------------------------------------------
def _main() -> int:
    from rich.markdown import Markdown
    from rich.panel import Panel

    from src.config import load_settings
    from src.observability import new_run_id, setup_logging

    parser = argparse.ArgumentParser(description="Show one GitHub issue, or list open issues.")
    parser.add_argument("repo", help="Repository as owner/name, e.g. psf/requests")
    parser.add_argument("number", type=int, nargs="?", help="Issue number (omit when using --list)")
    parser.add_argument("--list", action="store_true", help="List open issues (pull requests excluded)")
    parser.add_argument("--label", help="Only issues with this label (with --list)")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIST_LIMIT,
                        help=f"Max issues to list (default {DEFAULT_LIST_LIMIT}, max {MAX_LIST_LIMIT})")
    args = parser.parse_args()

    settings = load_settings()
    setup_logging(settings.log_file)
    run_id = new_run_id()
    console = Console()

    if args.list:
        try:
            issues = list_open_issues(args.repo, args.label, args.limit)
        except GitHubClientError as e:
            console.print(f"[bold red]Error:[/] {e}")
            return 1
        print_issue_table(console, args.repo, issues, args.label)
        if args.limit > MAX_LIST_LIMIT:
            console.print(f"[dim]--limit capped at {MAX_LIST_LIMIT}.[/]")
        console.print(f"[dim]run_id={run_id}[/]")
        return 0

    if args.number is None:
        parser.error("give an issue number, or use --list")

    try:
        client = build_client()
        info = fetch_issue(client, args.repo, args.number)
    except GitHubClientError as e:
        console.print(f"[bold red]Error:[/] {e}")
        return 1

    if info.is_pull_request:
        console.print("[yellow]Note: this number is a pull request, not an issue.[/]")

    console.print(f"[bold]{info.title}[/]")
    console.print(f"State:  {info.state}")
    console.print(f"Labels: {', '.join(info.labels) or '(none)'}")
    console.print(f"URL:    {info.url}")
    console.print(Panel(Markdown(info.body or "_(no description)_"), title="Body"))

    # Observability: GitHub returns rate-limit info in response headers on every
    # call, so reading it here costs no extra request.
    remaining, limit = rate_limit_status(client)
    console.print(f"[dim]GitHub rate limit: {remaining}/{limit} requests left this hour[/]")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
