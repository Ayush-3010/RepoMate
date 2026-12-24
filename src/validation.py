"""
Output validation for fix suggestions. It runs BEFORE an answer is cached, so a
wrong answer is never stored and then served again on every run (cache poisoning).

1. check_line_refs      every `path:line` the answer cites exists in the repo.
2. check_symptom_focus  the code the fix changes is about the symptom in the issue
                        TITLE ("temperature"), not about some other, more obvious bug.

Both checks are plain code, not another LLM call: fast, free, testable, and they
give the same verdict every time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from src.github_client import IssueInfo
from src.retriever import Hit, extract_terms

# Matches script.js:27, `src/a.py:10-12`, ... with or without backticks, but not URLs.
LINE_REF_RE = re.compile(r"(?<![\w/:.-])((?:[\w.-]+/)*[\w-]+\.\w+):(\d+)(?:-(\d+))?\b")

# Words that say HOW something is wrong, not WHAT is wrong. They match unrelated
# code ("lower" in toLowerCase, "valid" in validate), so they are never focus terms.
GENERIC_WORDS = {
    "shown", "show", "shows", "showing", "displayed", "display", "displays", "lower", "higher",
    "wrong", "incorrect", "correct", "actual", "expected", "every", "valid", "invalid", "found",
    "always", "never", "value", "values", "instead", "missing", "broken", "fails", "failed",
    "failing", "crash", "crashes", "same", "different", "sometimes", "page", "app", "isn",
}
MIN_PREFIX = 4         # "temp" counts as "temperature"; shorter word parts must match exactly
MAX_RANGE_LINES = 20   # a fix that cites more lines than this is too vague to check line by line
DOC_SUFFIXES = {".md", ".rst", ".txt"}

_TOKEN_RE = re.compile(r"[A-Za-z0-9_$]+")
_PART_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
_INLINE_RE = re.compile(r"`([^`\n]+)`")
_HEADING_RE = re.compile(r"^#{1,6}\s+(\S.*)$")


# ---------------------------------------------------------------------------
# Focus terms: what the issue is about
# ---------------------------------------------------------------------------
def focus_terms(issue: IssueInfo) -> list[str]:
    """Specific words from the issue TITLE, the shortest statement of the symptom.

    The body is not used: it describes context ("when I search for a city") and
    even things that work fine ("city name looks correct").
    """
    terms: list[str] = []
    for t in extract_terms(issue.title):
        word = t.text.lower()
        if word not in GENERIC_WORDS and word not in terms:
            terms.append(word)
    return terms


def word_parts(text: str) -> set[str]:
    """Identifiers and their camelCase/snake_case parts, lower-cased:
    'weatherData.main.temp_min' -> {weatherdata, weather, data, main, temp_min, temp, min}."""
    parts: set[str] = set()
    for token in _TOKEN_RE.findall(text):
        parts.add(token.lower())
        parts.update(p.lower() for p in _PART_RE.findall(token))
    return parts


def _matches(term: str, parts: set[str], text_lower: str) -> bool:
    if " " in term:  # a quoted phrase from the title: plain substring match
        return term in text_lower
    for p in parts:
        if p == term:
            return True
        # Prefix match both ways: "temp" ~ "temperature", "cityy" ~ "city".
        if len(p) >= MIN_PREFIX and len(term) >= MIN_PREFIX and (p.startswith(term) or term.startswith(p)):
            return True
    return False


def line_mentions(text: str, terms: list[str]) -> list[str]:
    """The focus terms this code mentions. Used for the `>|` markers in the
    prompt AND for checking the answer, so both follow the same rule."""
    if not terms:
        return []
    parts, low = word_parts(text), text.lower()
    return [t for t in terms if _matches(t, parts, low)]


def _file_lines(repo_root: Path, path: str) -> list[str] | None:
    try:
        return (repo_root / path).read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except OSError:
        return None


def focus_lines(hits: list[Hit], repo_root: Path, terms: list[str], limit: int = 8) -> list[str]:
    """`path:line` of code lines in the retrieved chunks that mention the symptom
    (docs skipped): the places a human would grep first."""
    out: list[str] = []
    for h in hits:
        if Path(h.path).suffix.lower() in DOC_SUFFIXES:
            continue
        lines = _file_lines(repo_root, h.path) or []
        for n in range(h.start_line, min(h.end_line, len(lines)) + 1):
            if line_mentions(lines[n - 1], terms) and f"{h.path}:{n}" not in out:
                out.append(f"{h.path}:{n}")
    return out[:limit]


# ---------------------------------------------------------------------------
# Reading the answer
# ---------------------------------------------------------------------------
def answer_section(answer: str, name: str) -> str | None:
    """Text under the '## <name>' heading (until the next heading), or None.
    Lines inside ``` code fences never count as headings (a Python comment starts with #)."""
    found: str | None = None
    collecting = in_fence = False
    for line in answer.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        elif not in_fence and (m := _HEADING_RE.match(line)):
            if collecting:
                break  # the next heading ends the section
            if m.group(1).strip().lower().startswith(name.lower()):
                collecting, found = True, ""
            continue
        if collecting:
            found += line + "\n"
    return found


@dataclass
class FixRef:
    path: str
    start: int
    end: int
    code: str  # the code the answer proposes for this location

    @property
    def label(self) -> str:
        return f"{self.path}:{self.start}" + (f"-{self.end}" if self.end != self.start else "")


def fix_refs(answer: str) -> list[FixRef]:
    """Locations the Suggested fix changes, each with the code proposed for it.
    Only code (``` blocks and `inline code`) is kept, never the explanation:
    prose can use the issue's words while changing the wrong line."""
    text = answer_section(answer, "suggested fix")
    if text is None:  # model ignored the format: fall back to every ref in the answer
        text = answer
    matches = list(LINE_REF_RE.finditer(text))
    refs: dict[str, FixRef] = {}
    for i, m in enumerate(matches):
        body = text[m.end(): matches[i + 1].start() if i + 1 < len(matches) else len(text)]
        code = "\n".join(_FENCE_RE.findall(body) + _INLINE_RE.findall(_FENCE_RE.sub("", body)))
        ref = FixRef(m.group(1), int(m.group(2)), int(m.group(3) or m.group(2)), code)
        if ref.label in refs:
            refs[ref.label].code += "\n" + code
        else:
            refs[ref.label] = ref
    return list(refs.values())


# ---------------------------------------------------------------------------
# Check 1: cited locations exist
# ---------------------------------------------------------------------------
def check_line_refs(answer: str, repo_root: Path) -> list[str]:
    """Every `path:line` the answer cites must exist in the repo."""
    problems = []
    for path, start, end in sorted(set(LINE_REF_RE.findall(answer))):
        lines = _file_lines(repo_root, path)
        if lines is None:
            problems.append(f"{path} (no such file)")
            continue
        last = int(end or start)
        if last > len(lines):
            problems.append(f"{path}:{last} (file has {len(lines)} lines)")
    return problems


# ---------------------------------------------------------------------------
# Check 2: the fix is about THIS issue's symptom
# ---------------------------------------------------------------------------
@dataclass
class FocusCheck:
    status: str                   # ok | off_focus | no_fix_lines | skipped
    terms: list[str]
    on_focus: list[str] = field(default_factory=list)
    off_focus: list[str] = field(default_factory=list)

    @property
    def cacheable(self) -> bool:
        return self.status in ("ok", "skipped")


def check_symptom_focus(answer: str, issue: IssueInfo, repo_root: Path) -> FocusCheck:
    """A changed location is ON focus when the cited line(s) or the proposed code
    mention a focus term. One off-focus location fails the check: it means the
    fix (also) changes code that belongs to a different symptom."""
    terms = focus_terms(issue)
    if not terms:
        return FocusCheck("skipped", terms)  # nothing specific in the title to check against
    refs = fix_refs(answer)
    if not refs:
        return FocusCheck("no_fix_lines", terms)
    check = FocusCheck("ok", terms)
    for ref in refs:
        lines = _file_lines(repo_root, ref.path) or []
        cited = ""
        if ref.end - ref.start < MAX_RANGE_LINES:
            cited = "\n".join(lines[ref.start - 1: ref.end])
        if line_mentions(cited + "\n" + ref.code, terms):
            check.on_focus.append(ref.label)
        else:
            check.off_focus.append(ref.label)
    if check.off_focus:
        check.status = "off_focus"
    return check
