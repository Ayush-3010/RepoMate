"""
Chat follow-ups (Step 5).

Each question is a fresh request that must fit in the context window:

  PINNED   system rules + issue + the original fix suggestion   (always sent)
  MEMORY   recent turns word for word (questions + answers only, no code)
  SUMMARY  rolling summary of older turns (when memory overflowed)
  CODE     chunks for THIS question first, then recently used ones (LRU), until the budget is full
  QUESTION the new question
  + reserve for the answer
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

from src.config import Settings
from src.github_client import GitHubClientError, IssueInfo, list_open_issues, print_issue_table
from src.indexer import GITHUB_RE
from src.llm import LLM, CircuitOpenError, LLMError
from src.observability import log_event
from src.prompts import (
    CHAT_SYSTEM_PROMPT, DIAGNOSE_INSTRUCTION, MAX_CHAT_ISSUE_CHARS, MAX_CHAT_QUESTION_CHARS,
    SAFETY_MARGIN_TOKENS, SUMMARY_PROMPT, estimate_tokens, format_chunk, format_issue, numbered_chunk,
)
from src.retriever import Hit, retrieve

HISTORY_BUDGET_TOKENS = 1800  # compact older turns once memory grows past this
RETRIEVE_TOP_K = 4            # fresh chunks fetched per question
MESSAGE_OVERHEAD_TOKENS = 8   # role markers etc. per message (rough)

# No square brackets here: rich would treat "[label]" as a style tag and hide it.
HELP = ("Commands: /issues or /issues LABEL (list open issues)  /issue N (switch issue)  /chunks (code in context)  "
        "/clear (forget the chat, keep issue + fix)  /help  /exit")


# ---------------------------------------------------------------------------
# Streaming helper shared by the agent's first answer and every chat answer
# ---------------------------------------------------------------------------
def stream_answer(llm: LLM, messages: list[dict], console: Console, status_msg: str,
                  max_output_tokens: int | None = None) -> tuple[str, str | None, bool]:
    """Stream the answer to the console.

    Returns (text, failure_message_or_None, interrupted). Ctrl+C while the
    answer streams stops it and keeps the partial text (cancellation).
    """
    parts: list[str] = []
    stream = llm.stream_chat(messages, max_output_tokens=max_output_tokens)
    try:
        with console.status(status_msg):
            first = next(stream, "")
        if first:
            parts.append(first)
            console.print(first, end="", markup=False, highlight=False, soft_wrap=True)
        for text in stream:
            parts.append(text)
            console.print(text, end="", markup=False, highlight=False, soft_wrap=True)
        console.print()
        return "".join(parts), None, False
    except KeyboardInterrupt:
        console.print("\n[yellow](answer stopped)[/]")
        return "".join(parts), None, True
    except CircuitOpenError as e:
        return "".join(parts), f"Ollama looks down: {e} (it failed several times in a row).", False
    except LLMError as e:
        console.print()
        return "".join(parts), str(e), False
    finally:
        stream.close()  # closes the HTTP stream if we stopped early


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
@dataclass
class ChunkEntry:
    hit: Hit
    section: str        # formatted, line-numbered code block
    tokens: int
    added_turn: int
    last_used_turn: int = -1


@dataclass
class Turn:
    question: str
    answer: str

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.question) + estimate_tokens(self.answer) + 2 * MESSAGE_OVERHEAD_TOKENS


class ChatSession:
    def __init__(self, *, target: str, repo_root: Path, issue: IssueInfo, fix_answer: str,
                 initial_hits: list[Hit], llm: LLM, settings: Settings, console: Console, run_dir: Path):
        self.target, self.repo_root = target, repo_root
        self.llm, self.settings, self.console = llm, settings, console
        self.transcript = run_dir / "chat.md"
        self.turn = 0
        self.load_issue(issue, fix_answer, initial_hits)

    def load_issue(self, issue: IssueInfo, fix_answer: str, hits: list[Hit]) -> None:
        """(Re)pin an issue + its fix. Also used by /issue N: memory and chunks start fresh."""
        self.issue = issue
        self.history: list[Turn] = []
        self.summary = ""
        self.chunks: dict[tuple, ChunkEntry] = {}
        self.last_context: list[tuple] = []
        self._add_hits(hits)

        issue_block, _ = format_issue(issue, MAX_CHAT_ISSUE_CHARS)
        # PINNED: replayed as the start of every request.
        self.pinned = [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": issue_block + DIAGNOSE_INSTRUCTION},
            {"role": "assistant", "content": fix_answer},
        ]
        self.pinned_tokens = sum(estimate_tokens(m["content"]) + MESSAGE_OVERHEAD_TOKENS for m in self.pinned)

    # -- code context -------------------------------------------------------
    def _add_hits(self, hits: list[Hit]) -> int:
        """Add retrieved chunks to the pool. Returns how many were new."""
        new = 0
        for h in hits:
            if h.key in self.chunks:
                continue
            code = numbered_chunk(self.repo_root, h)
            if code is None:
                continue
            section = format_chunk(h, code)
            self.chunks[h.key] = ChunkEntry(h, section, estimate_tokens(section), added_turn=self.turn)
            new += 1
        return new

    def _select_chunks(self, fresh_keys: list[tuple], room: int) -> list[tuple]:
        """This question's chunks first, then least-recently-used last (LRU)."""
        others = sorted(
            (k for k in self.chunks if k not in fresh_keys),
            key=lambda k: (self.chunks[k].last_used_turn, self.chunks[k].added_turn),
            reverse=True,
        )
        selected = []
        for key in [k for k in fresh_keys if k in self.chunks] + others:
            if len(selected) >= self.settings.max_context_chunks:
                break  # chunk cap (token saving)
            entry = self.chunks[key]
            if entry.tokens <= room:
                selected.append(key)
                room -= entry.tokens
        return selected

    # -- memory -------------------------------------------------------------
    def _history_tokens(self) -> int:
        return sum(t.tokens for t in self.history)

    def _compact(self) -> None:
        """Rolling summary: fold the oldest turns into self.summary."""
        target = HISTORY_BUDGET_TOKENS // 2
        old: list[Turn] = []
        while len(self.history) > 1 and self._history_tokens() > target:
            old.append(self.history.pop(0))
        if not old:
            return
        convo = "\n\n".join(f"Developer: {t.question}\nRepoMate: {t.answer}" for t in old)
        messages = [
            {"role": "system", "content": SUMMARY_PROMPT},
            {"role": "user", "content": f"Existing summary:\n{self.summary or '(none)'}\n\nNew conversation to merge:\n{convo}"},
        ]
        try:
            with self.console.status(f"Memory is full: summarizing {len(old)} older turn(s) (about a minute on CPU)..."):
                self.summary = "".join(self.llm.stream_chat(messages, max_output_tokens=400)).strip()
            method = "summary"
        except (LLMError, CircuitOpenError) as e:
            # Fallback: plain truncation. The chat keeps working; detail is lost.
            self.summary = (self.summary + f"\n- ({len(old)} earlier turn(s) were dropped: memory full and summarizing failed.)").strip()
            method = "truncated"
            log_event("history_compaction_failed", error=str(e))
        log_event("history_compacted", method=method, turns_compacted=len(old),
                  summary_tokens=estimate_tokens(self.summary))
        self.console.print(f"[dim]Memory: {len(old)} older turn(s) {'summarized' if method == 'summary' else 'dropped'}.[/]")

    # -- one question -------------------------------------------------------
    def _build(self, question: str, fresh_keys: list[tuple]) -> tuple[list[dict], list[tuple], int]:
        s = self.settings
        budget = s.llm_num_ctx - s.chat_max_output_tokens - SAFETY_MARGIN_TOKENS
        summary_block = f"<conversation_summary>\n{self.summary}\n</conversation_summary>\n\n" if self.summary else ""
        question_block = summary_block + "Question: " + question
        history_msgs = []
        for t in self.history:
            history_msgs += [{"role": "user", "content": t.question}, {"role": "assistant", "content": t.answer}]

        used = (self.pinned_tokens + self._history_tokens() + estimate_tokens(question_block)
                + estimate_tokens("<code_context>\n</code_context>\n\n") + MESSAGE_OVERHEAD_TOKENS)
        keys = self._select_chunks(fresh_keys, max(0, budget - used))
        code = "\n\n".join(self.chunks[k].section for k in keys)
        used += sum(self.chunks[k].tokens for k in keys)
        final_user = f"<code_context>\n{code}\n</code_context>\n\n{question_block}"
        return self.pinned + history_msgs + [{"role": "user", "content": final_user}], keys, used

    def ask(self, question: str) -> None:
        question = question[:MAX_CHAT_QUESTION_CHARS]
        self.turn += 1
        t0 = time.perf_counter()

        # 1. Re-retrieve. Query = question + issue title, so vague follow-ups
        #    ("what about the HTML?") still search in the right area.
        hits, _, _ = retrieve(self.target, f"{question}\n{self.issue.title}", self.settings,
                              self.console, top_k=RETRIEVE_TOP_K)
        new_chunks = self._add_hits(hits)
        retrieval_s = time.perf_counter() - t0

        # 2. Keep memory inside its budget.
        compacted = False
        if self._history_tokens() > HISTORY_BUDGET_TOKENS:
            self._compact()
            compacted = True

        # 3. Build the request and stream the answer.
        messages, keys, est_tokens = self._build(question, [h.key for h in hits])
        self.console.print(
            f"[dim]context: {len(keys)} chunks ({new_chunks} new) | {len(self.history)} turns in memory"
            f"{' + summary' if self.summary else ''} | ~{est_tokens}/{self.settings.llm_num_ctx} tokens[/]"
        )
        answer, failure, interrupted = stream_answer(
            self.llm, messages, self.console,
            f"Thinking (about {est_tokens // 45 + 5}s on CPU before the first word)...",
            max_output_tokens=self.settings.chat_max_output_tokens,
        )
        stats = self.llm.last_stats

        if failure:
            # Don't record a broken turn: memory stays consistent.
            log_event("chat_turn_failed", turn=self.turn, error=failure)
            self.console.print(Panel(f"{failure}\nYour question was not added to memory; try again later.",
                                     title="No answer", border_style="red"))
            return

        if answer:
            self.history.append(Turn(question, answer + ("\n[answer interrupted by user]" if interrupted else "")))
        for k in keys:
            self.chunks[k].last_used_turn = self.turn
        self.last_context = keys

        log_event(
            "chat_turn", turn=self.turn, model=stats.model,
            latency_s=round(time.perf_counter() - t0, 1), retrieval_s=round(retrieval_s, 2),
            time_to_first_token_s=round(stats.time_to_first_token_s, 1),
            prompt_tokens_est=est_tokens, prompt_tokens_actual=stats.prompt_tokens,
            output_tokens=stats.output_tokens, chunks_in_context=len(keys), chunks_new=new_chunks,
            history_turns=len(self.history), history_tokens=self._history_tokens(),
            summary_tokens=estimate_tokens(self.summary) if self.summary else 0,
            compacted=compacted, interrupted=interrupted, truncated=stats.truncated,
        )
        self.console.print(
            f"[dim]first token {stats.time_to_first_token_s:.0f}s | total {time.perf_counter() - t0:.0f}s | "
            f"prompt {stats.prompt_tokens} tokens (est {est_tokens}) | answer {stats.output_tokens} tokens[/]"
        )
        with self.transcript.open("a", encoding="utf-8") as f:
            f.write(f"## you (turn {self.turn})\n{question}\n\n## RepoMate\n{answer}\n\n")

    # -- commands -----------------------------------------------------------
    def show_chunks(self) -> None:
        table = Table(title=f"Code chunks in this session ({len(self.chunks)})")
        for col in ("File", "Lines", "Added (turn)", "Last used", "In last prompt", "~Tokens"):
            table.add_column(col)
        for key, e in sorted(self.chunks.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            table.add_row(e.hit.path, f"{e.hit.start_line}-{e.hit.end_line}", str(e.added_turn),
                          "-" if e.last_used_turn < 0 else str(e.last_used_turn),
                          "yes" if key in self.last_context else "", str(e.tokens))
        self.console.print(table)

    def clear(self) -> None:
        self.history.clear()
        self.summary = ""
        log_event("chat_cleared", turn=self.turn)
        self.console.print("[dim]Conversation memory cleared (issue, fix suggestion and code chunks kept).[/]")


def _switch_issue(session: ChatSession, console: Console, arg: str, on_issue) -> None:
    """/issue N: run the full fix pipeline for N, then swap the pinned issue and clear memory."""
    if on_issue is None:
        console.print("[yellow]/issue is not available in this session.[/]")
        return
    if not arg.isdigit():
        console.print("[yellow]Usage: /issue N   (for example: /issue 2)[/]")
        return
    number = int(arg)
    if number == session.issue.number:
        console.print(f"[dim]Already on issue #{number}.[/]")
        return
    old = session.issue.number
    result = on_issue(number)  # prints the new issue, retrieval and fix (or a cached fix)
    if result is None:
        # Nothing changes until the new issue is fully ready, so a failure leaves the session intact.
        console.print(f"[yellow]Could not switch; still on issue #{old}.[/]")
        return
    session.load_issue(result.issue, result.answer, result.hits)
    log_event("issue_switched", from_issue=old, to_issue=number, from_cache=result.from_cache)
    console.print(Rule(f"Now chatting about issue #{number} (memory cleared)"))


def _list_issues(session: ChatSession, console: Console, label: str) -> None:
    """/issues [label]: show open issues of this repo; the current one is marked."""
    if not GITHUB_RE.match(session.target):
        console.print("[yellow]/issues needs a GitHub repo (owner/repo), not a local folder.[/]")
        return
    try:
        with console.status("Fetching open issues from GitHub..."):
            issues = list_open_issues(session.target, label or None)
    except GitHubClientError as e:
        console.print(f"[red]GitHub:[/] {e}")
        return
    print_issue_table(console, session.target, issues, label or None, current=session.issue.number)
    if issues:
        console.print("[dim]Switch with /issue N[/]")


def run_chat(session: ChatSession, console: Console, on_issue=None) -> None:
    """on_issue(n) -> FixResult | None is injected by the agent (avoids a circular import)."""
    console.print(Rule("Chat about this issue or anything in the repo"))
    console.print(f"[dim]{HELP}\nCtrl+C stops an answer while it streams.[/]")
    log_event("chat_started")
    while True:
        try:
            question = console.input("\n[bold cyan]you>[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        cmd = question.lower()
        if cmd in ("/exit", "/quit"):
            break
        if cmd == "/chunks":
            session.show_chunks()
        elif cmd == "/clear":
            session.clear()
        elif cmd == "/issues" or cmd.startswith("/issues "):
            # keep the label's original case: GitHub label matching is case-sensitive for some repos
            _list_issues(session, console, question[len("/issues"):].strip())
        elif cmd == "/issue" or cmd.startswith("/issue "):
            try:
                _switch_issue(session, console, cmd[len("/issue"):].strip(), on_issue)
            except KeyboardInterrupt:
                console.print(f"\n[yellow](stopped; still on issue #{session.issue.number})[/]")
        elif cmd == "/help":
            console.print(HELP)
        elif cmd.startswith("/"):
            console.print(f"[yellow]Unknown command.[/] {HELP}")
        else:
            console.print("[bold green]RepoMate>[/]")
            try:
                session.ask(question)
            except KeyboardInterrupt:  # e.g. Ctrl+C during retrieval or summarizing
                console.print("\n[yellow](stopped)[/]")
    log_event("chat_ended", turns=session.turn)
    console.print("[dim]Chat ended. Transcript: " + str(session.transcript) + "[/]")
