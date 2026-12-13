from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass


DIFF_FILE_HEADERS = ("--- ", "+++ ")
_FENCED_DIFF_RE = re.compile(
    r"^(?:Diff:(?: \+(?P<added>\d+) -(?P<removed>\d+))?[ \t]*\r?\n)?"
    r"```diff[ \t]*\r?\n(?P<body>.*?)(?:(?P<close>^```[ \t]*\r?$)|\Z)",
    re.MULTILINE | re.DOTALL,
)
_TRUNCATION_RE = re.compile(r"^\.\.\. \[TRUNCATED from \d+ chars \| source=[^\r\n]+\]\r?$", re.MULTILINE)


@dataclass(frozen=True)
class FencedDiff:
    text: str
    span: tuple[int, int]
    totals: tuple[int, int] | None
    truncated: bool


def iter_fenced_diffs(content: str) -> Iterator[FencedDiff]:
    for match in _FENCED_DIFF_RE.finditer(content):
        body = match.group("body")
        end = match.end()
        if match.group("close"):
            # New previews close the diff fence before emitting the truncation footer.
            footer = _TRUNCATION_RE.match(content, end + 1)
            if footer:
                end = footer.end()
        else:
            # Old results may have lost the closing fence at the output limit.
            footer = _TRUNCATION_RE.search(body)
            if footer is None:
                continue
            body = body[:footer.start()]
        diff_text = body.rstrip("\r\n")
        if not diff_text:
            continue
        added, removed = match.group("added", "removed")
        totals = (int(added), int(removed)) if added is not None else None
        yield FencedDiff(diff_text, (match.start(), end), totals, footer is not None)


def count_diff_lines(diff_text: str) -> tuple[int, int]:
    added = removed = 0
    in_hunk = False
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            in_hunk = False
        elif line.startswith("@@ -"):
            in_hunk = True
        elif in_hunk or not line.startswith(DIFF_FILE_HEADERS):
            added += line.startswith("+")
            removed += line.startswith("-")
    return added, removed
