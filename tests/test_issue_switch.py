"""
Regression tests for "issue 2 got issue 1's fix" (two bugs in one file).

The fixture repo mirrors Ayush-3010/Weather-App: one script.js with TWO bugs
  fetchWeatherData   uses `cityy`        -> issue 1 "City not found error for every valid city"
  displayWeatherData shows main.temp_min -> issue 2 "Temperature shown is lower than actual temperature"

FakeLLM behaves like qwen2.5-coder:7b did on the real repo: asked about issue 2,
it first "fixes" the more obvious cityy bug, and fixes temp_min only after the
correction message. Everything runs offline: GitHub, git, Chroma and Ollama are faked.

Run:  python -m unittest tests.test_issue_switch -v
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import shutil
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rich.console import Console

import src.agent as agent
import src.chat as chat
from src.config import load_settings
from src.fix_cache import FixCache
from src.github_client import IssueInfo
from src.indexer import CHUNKER_VERSION, chunk_spans, index_fingerprint
from src.llm import GenerationStats, TokenUsage
from src.observability import Metrics, setup_logging
from src.prompts import SYSTEM_PROMPT
from src.retriever import Hit, extract_terms, keyword_search
from src.validation import check_symptom_focus, focus_terms

REPO = "owner/weather"
ISSUES = {
    1: IssueInfo(repo=REPO, number=1, title="City not found error for every valid city",
                 body="BODY-ONE: searching London says City not found.", state="open",
                 updated_at="2026-01-01T00:00:00+00:00"),
    2: IssueInfo(repo=REPO, number=2, title="Temperature shown is lower than actual temperature",
                 body="BODY-TWO: When I search for a city, the temperature displayed is lower than the actual "
                      "current temperature. City name and description look correct.",
                 state="open", updated_at="2026-01-02T00:00:00+00:00"),
}

SCRIPT = "\n".join([
    "document.addEventListener('DOMContentLoaded', () => {",
    "  const cityInput = document.getElementById('city-input');",
    "  const cityName = document.getElementById('city-name');",
    "  const temperature = document.getElementById('temperature');",
    "  const description = document.getElementById('description');",
    '  const API_key = "YOUR_API_KEY";',
    "",
    "  getWeatherBtn.addEventListener('click', async () => {",
    "    const city = cityInput.value.trim();",
    "    const weatherData = await fetchWeatherData(city);",
    "    displayWeatherData(weatherData);",
    "  });",
    "",
    "  async function fetchWeatherData(city) {",
    "    const url = `https://api.openweathermap.org/data/2.5/weather?q=${cityy}&units=metric&appid=${API_key}`;",
    "    const response = await fetch(url);",
    "    if (!response.ok) {",
    '      throw new Error("City not found");',
    "    }",
    "    return await response.json();",
    "  }",
    "",
    "  function displayWeatherData(weatherData) {",
    "    cityName.innerHTML = `City: ${weatherData.name}`;",
    "    temperature.innerHTML = `Temperature: ${weatherData.main.temp_min}&deg;C`;",
    "    description.innerHTML = `Description: ${weatherData.weather[0].description}`;",
    "  }",
    "});",
]) + "\n"
LINES = SCRIPT.splitlines()
CITY_LINE = next(n for n, line in enumerate(LINES, 1) if "${cityy}" in line)  # issue 1's bug
TEMP_LINE = next(n for n, line in enumerate(LINES, 1) if "temp_min" in line)  # issue 2's bug
README = "# Weather App\n\nSearch weather by city name.\n\n- Displays temperature and weather description\n"

# The prose deliberately mentions the temperature: the check must judge the CODE, not the words.
CITY_FIX = f"""## Root cause
- `script.js:{CITY_LINE}` uses the undefined `cityy`, so every request fails and no temperature is shown.
## Suggested fix
`script.js:{CITY_LINE}`
```
    const url = `https://api.openweathermap.org/data/2.5/weather?q=${{city}}&units=metric&appid=${{API_key}}`;
```
## Test plan
- Search London.
## Confidence
High
## Risks
- None."""

TEMP_FIX = f"""## Root cause
- `script.js:{TEMP_LINE}` shows `main.temp_min` (the day's minimum) instead of the current `main.temp`.
## Suggested fix
`script.js:{TEMP_LINE}`
```
    temperature.innerHTML = `Temperature: ${{weatherData.main.temp}}&deg;C`;
```
## Test plan
- Compare with another weather site.
## Confidence
High
## Risks
- None."""

BOTH_FIX = TEMP_FIX.replace("## Test plan", CITY_FIX.split("## Suggested fix\n")[1].split("## Test plan")[0] + "## Test plan")


class FakeLLM:
    """Records every prompt. For issue 2 it first fixes the obvious cityy bug and
    only fixes temp_min after a correction; stubborn=True never corrects itself."""

    model = "fake-model"

    def __init__(self, stubborn: bool = False):
        self.stubborn = stubborn
        self.calls: list[list[dict]] = []
        self.last_stats = GenerationStats(model=self.model)
        self.usage = TokenUsage()

    def stream_chat(self, messages, max_output_tokens=None):
        self.calls.append(messages)
        self.last_stats = GenerationStats(model=self.model, prompt_tokens=10, output_tokens=5)
        if messages[0]["content"] != SYSTEM_PROMPT:
            yield "CHAT ANSWER"  # a chat question, not a fix request
            return
        corrected = messages[-1]["content"].startswith("Your previous answer")
        if "Issue #2:" in messages[1]["content"] and corrected and not self.stubborn:
            yield TEMP_FIX
        else:
            yield CITY_FIX  # the more obvious bug, whatever the issue


class RepoFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.repo_root = self.tmp / "repo"
        self.repo_root.mkdir()
        (self.repo_root / "script.js").write_text(SCRIPT, encoding="utf-8", newline="\n")
        (self.repo_root / "README.md").write_text(README, encoding="utf-8", newline="\n")
        self.settings = dataclasses.replace(
            load_settings(), state_dir=self.tmp / "state", log_file=self.tmp / "logs" / "test.jsonl")
        setup_logging(self.settings.log_file)


class IssueSwitchTest(RepoFixture):
    """The whole pipeline (agent + chat), with GitHub, git, Chroma and Ollama faked."""

    def setUp(self):
        super().setUp()
        self.queries: list[str] = []
        self.pulls = self.index_runs = 0
        self.commit = "abc123"
        spans = chunk_spans(SCRIPT, "javascript", 60, 10)
        fetch_chunk = next(s[:2] for s in spans if s[0] <= CITY_LINE <= s[1])
        display_chunk = next(s[:2] for s in spans if s[0] <= TEMP_LINE <= s[1])

        def fake_retrieve(target, query, settings, console, top_k=5, mode="hybrid"):
            self.queries.append(query)
            first, second = (display_chunk, fetch_chunk) if "Temperature" in query else (fetch_chunk, display_chunk)
            # README first (as the real hybrid ranking had it), then BOTH functions: both bugs reach the prompt.
            hits = [Hit("README.md", 1, 5, ""), Hit("script.js", *first, ""), Hit("script.js", *second, "")]
            return hits, Metrics(), []

        def fake_resolve_repo(target, settings, console):
            self.pulls += 1  # the real one runs git pull --ff-only
            return self.repo_root, "owner__weather"

        def fake_index_repo(repo_root, label, settings, console, reset=False):
            self.index_runs += 1

        for p in [
            mock.patch.object(agent, "fetch_issue", lambda client, repo, n: ISSUES[n]),
            mock.patch.object(agent, "build_client", lambda: None),
            mock.patch.object(agent, "retrieve", fake_retrieve),
            mock.patch.object(chat, "retrieve", fake_retrieve),
            mock.patch.object(agent, "resolve_repo", fake_resolve_repo),
            mock.patch.object(agent, "index_repo", fake_index_repo),
            mock.patch.object(agent, "repo_commit", lambda root: (self.commit, "")),
        ]:
            p.start()
            self.addCleanup(p.stop)

    def make_ctx(self, llm: FakeLLM) -> agent.AgentContext:
        return agent.AgentContext(repo=REPO, settings=self.settings, console=Console(file=io.StringIO(), width=120),
                                  llm=llm, cache=FixCache(self.settings), run_dir=self.tmp, run_id="test",
                                  top_k=5, use_cache=True)

    def cache_rows(self) -> list[tuple]:
        con = sqlite3.connect(self.settings.state_dir / "repomate.db")
        rows = con.execute("SELECT issue_number, cache_key, answer FROM fix_cache ORDER BY issue_number").fetchall()
        con.close()
        return rows

    def test_switch_issue_1_to_2_gives_the_issue_2_fix(self):
        llm = FakeLLM()
        ctx = self.make_ctx(llm)
        first = agent.generate_fix(ctx, 1)
        self.assertEqual(first.answer, CITY_FIX)
        session = chat.ChatSession(target=REPO, repo_root=self.repo_root, issue=first.issue,
                                   fix_answer=first.answer, initial_hits=first.hits, llm=llm,
                                   settings=self.settings, console=ctx.console, run_dir=self.tmp)
        with mock.patch.object(sys, "stdin", io.StringIO("/issue 2\nwhat is wrong?\n")):
            chat.run_chat(session, ctx.console, on_issue=lambda n: agent.generate_fix(ctx, n))
        t1, t2 = ISSUES[1].title, ISSUES[2].title

        # 1. The chat now holds issue 2 and its CORRECT fix (temp_min), not the cityy fix.
        self.assertEqual(session.issue.number, 2)
        self.assertEqual(session.pinned[2]["content"], TEMP_FIX)

        # 2. LLM calls: fix #1, fix #2 (wrong bug), corrected retry for #2, the chat question.
        self.assertEqual(len(llm.calls), 4)
        retry = llm.calls[2]
        self.assertEqual(retry[-2], {"role": "assistant", "content": CITY_FIX})
        correction = retry[-1]["content"]
        self.assertIn(f"script.js:{CITY_LINE}", correction)  # names the wrong change
        self.assertIn(t2, correction)                         # restates the symptom
        self.assertIn(f"script.js:{TEMP_LINE}", correction)  # points at code that mentions it

        # 3. Cache: one row per issue, different keys; issue 2 holds the corrected answer only.
        rows = self.cache_rows()
        self.assertEqual([r[0] for r in rows], [1, 2])
        self.assertNotEqual(rows[0][1], rows[1][1], "cache keys for issue 1 and 2 must differ")
        self.assertEqual(rows[0][2], CITY_FIX)
        self.assertEqual(rows[1][2], TEMP_FIX, "the wrong-symptom answer must never be cached for issue 2")

        # 4. Retrieval query and fix prompt for issue 2 contain issue 2 only; docs come after code.
        q2 = self.queries[1]
        self.assertIn(t2, q2)
        self.assertNotIn(t1, q2)
        self.assertNotIn("BODY-ONE", q2)
        fix2 = "\n".join(m["content"] for m in llm.calls[1])
        self.assertIn("Issue #2: " + t2, fix2)
        self.assertNotIn(t1, fix2)
        self.assertNotIn("BODY-ONE", fix2)
        self.assertLess(fix2.index("### script.js"), fix2.index("### README.md"))

        # 5. Chat memory was cleared on the switch; the next question sees issue 2 only.
        self.assertEqual([t.question for t in session.history], ["what is wrong?"])
        chat_prompt = "\n".join(m["content"] for m in llm.calls[3])
        self.assertIn(t2, chat_prompt)
        self.assertNotIn(t1, chat_prompt)

    def test_wrong_symptom_answer_is_never_cached(self):
        llm = FakeLLM(stubborn=True)
        ctx = self.make_ctx(llm)
        result = agent.generate_fix(ctx, 2)
        self.assertEqual(result.answer, CITY_FIX)  # still shown, with a warning...
        self.assertEqual(len(llm.calls), 2)        # first try + ONE corrected retry, no loop
        self.assertEqual(self.cache_rows(), [])    # ...but never cached
        self.assertIn("Not cached", ctx.console.file.getvalue())
        again = agent.generate_fix(ctx, 2)
        self.assertFalse(again.from_cache)
        self.assertEqual(len(llm.calls), 4)        # asked again instead of serving a wrong answer

    def test_switching_back_and_forth_uses_the_cache(self):
        llm = FakeLLM()
        ctx = self.make_ctx(llm)
        agent.generate_fix(ctx, 1)  # 1 LLM call
        agent.generate_fix(ctx, 2)  # 2 LLM calls (wrong bug, then corrected)
        back1, back2 = agent.generate_fix(ctx, 1), agent.generate_fix(ctx, 2)
        self.assertTrue(back1.from_cache and back2.from_cache)
        self.assertEqual((back1.answer, back2.answer), (CITY_FIX, TEMP_FIX))
        self.assertEqual(len(llm.calls), 3, "cache hits must not call the LLM")

    def test_switch_pulls_and_reindexes_only_when_the_commit_changes(self):
        ctx = self.make_ctx(FakeLLM())
        agent.generate_fix(ctx, 1)
        self.assertEqual((self.pulls, self.index_runs), (1, 1))
        agent.generate_fix(ctx, 2)  # /issue 2, nothing pushed in between
        self.assertEqual((self.pulls, self.index_runs), (2, 1), "same commit: pull, but no re-index")
        self.commit = "def456"      # someone pushed a commit
        again = agent.generate_fix(ctx, 1)
        self.assertEqual((self.pulls, self.index_runs), (3, 2), "new commit: re-index")
        self.assertFalse(again.from_cache, "new commit -> new cache key")


class SymptomCheckTest(RepoFixture):
    """validation.check_symptom_focus on its own."""

    def test_focus_terms_come_from_the_title_only(self):
        self.assertEqual(focus_terms(ISSUES[1]), ["city"])
        self.assertEqual(focus_terms(ISSUES[2]), ["temperature"])  # body words like "city" are ignored

    def test_fix_for_the_other_bug_fails_even_if_its_prose_mentions_the_symptom(self):
        self.assertIn("temperature", CITY_FIX.split("## Suggested fix")[0])
        check = check_symptom_focus(CITY_FIX, ISSUES[2], self.repo_root)
        self.assertEqual((check.status, check.off_focus), ("off_focus", [f"script.js:{CITY_LINE}"]))
        self.assertFalse(check.cacheable)

    def test_fix_for_the_right_bug_passes(self):
        self.assertEqual(check_symptom_focus(TEMP_FIX, ISSUES[2], self.repo_root).status, "ok")
        self.assertEqual(check_symptom_focus(CITY_FIX, ISSUES[1], self.repo_root).status, "ok")  # cityy ~ city

    def test_fixing_both_bugs_fails(self):
        check = check_symptom_focus(BOTH_FIX, ISSUES[2], self.repo_root)
        self.assertEqual((check.status, check.on_focus, check.off_focus),
                         ("off_focus", [f"script.js:{TEMP_LINE}"], [f"script.js:{CITY_LINE}"]))

    def test_answer_without_a_location_is_not_cacheable(self):
        answer = "## Root cause\n- Unclear.\n## Suggested fix\nChange the temperature code.\n## Test plan\n- x"
        check = check_symptom_focus(answer, ISSUES[2], self.repo_root)
        self.assertEqual(check.status, "no_fix_lines")
        self.assertFalse(check.cacheable)


class ChunkingAndRankingTest(RepoFixture):
    def test_two_bugs_land_in_different_chunks(self):
        spans = chunk_spans(SCRIPT, "javascript", 60, 10)
        fetch = next(s for s in spans if s[0] <= CITY_LINE <= s[1])
        display = next(s for s in spans if s[0] <= TEMP_LINE <= s[1])
        self.assertNotEqual(fetch, display)
        self.assertIn("async function fetchWeatherData", LINES[fetch[0] - 1])
        self.assertIn("function displayWeatherData", LINES[display[0] - 1])

    def test_chunker_version_is_part_of_the_index_fingerprint(self):
        self.assertIn(CHUNKER_VERSION, index_fingerprint(self.settings))

    def test_keyword_search_ranks_the_temperature_function_first(self):
        # BM25 length normalization: the short display function beats the longer setup
        # block, which matches the body's words ("city") more often just by being longer.
        (self.repo_root / "README.md").unlink()  # code only: putting docs after code is the agent's job
        raw = (self.repo_root / "script.js").read_bytes()
        spans = [(s, e) for s, e, _ in chunk_spans(raw.decode("utf-8"), "javascript", 60, 10)]
        stored = {"script.js": {"file_hash": hashlib.sha256(raw).hexdigest(), "chunks": spans}}
        issue = ISSUES[2]
        hits = keyword_search(self.repo_root, extract_terms(f"{issue.title}\n\n{issue.body}"), stored,
                              self.settings, Metrics(), n=5)
        display = next(s for s in spans if s[0] <= TEMP_LINE <= s[1])
        self.assertEqual((hits[0].start_line, hits[0].end_line), display)


if __name__ == "__main__":
    unittest.main()
