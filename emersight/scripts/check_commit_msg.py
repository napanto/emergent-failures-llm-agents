#!/usr/bin/env python3
"""Validate a commit message against the repository's conventions.

Installed as the ``commit-msg`` hook by pre-commit. The policy is the one in
``CONTRIBUTING.md``: Conventional Commits subject, 72-column limit, plain
ASCII, and a footer restricted to a small set of trailers.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

TYPES = (
    "feat",
    "fix",
    "docs",
    "refactor",
    "perf",
    "test",
    "build",
    "ci",
    "chore",
    "exp",
    "thesis",
)
SUBJECT_RE = re.compile(rf"^(?:{'|'.join(TYPES)})(?:\([a-z0-9._/-]+\))?!?: \S.*$")
ALLOWED_TRAILERS = {"Refs", "Closes", "Fixes", "See-also", "BREAKING CHANGE"}
FOOTER_LINE_RE = re.compile(r"^(BREAKING CHANGE|[A-Za-z][A-Za-z-]*): \S")
HYPHENATED_KEY_RE = re.compile(r"^([A-Z][A-Za-z]*(?:-[A-Za-z]+)+): ")
MAX_COLUMNS = 72
SCISSORS = "# ------------------------ >8 ------------------------"


def message_lines(raw: str) -> list[str]:
    """Return the message without comments, scissors content or trailing blanks."""
    lines: list[str] = []
    for line in raw.splitlines():
        if line.startswith(SCISSORS):
            break
        if line.startswith("#"):
            continue
        lines.append(line.rstrip())
    while lines and not lines[-1]:
        lines.pop()
    return lines


def trailers(lines: list[str]) -> list[tuple[int, str]]:
    """Return ``(line number, key)`` for every trailer the policy must check.

    Git treats the last paragraph as a trailer block only when every line in
    it looks like a trailer; the same rule applies here, so a wrapped prose
    line that happens to start with ``word:`` is not mistaken for a trailer.
    A hyphenated key such as ``Signed-off-by`` counts as a trailer wherever it
    occurs, because prose never starts a line that way.
    """
    body = list(enumerate(lines[1:], start=2))
    paragraphs: list[list[tuple[int, str]]] = [[]]
    for number, line in body:
        if line.strip():
            paragraphs[-1].append((number, line))
        elif paragraphs[-1]:
            paragraphs.append([])
    found: list[tuple[int, str]] = []
    last = paragraphs[-1]
    if last and all(FOOTER_LINE_RE.match(line) for _, line in last):
        for number, line in last:
            match = FOOTER_LINE_RE.match(line)
            assert match is not None
            found.append((number, match.group(1)))
    for number, line in body:
        match = HYPHENATED_KEY_RE.match(line)
        if match and (number, match.group(1)) not in found:
            found.append((number, match.group(1)))
    return found


def check(lines: list[str]) -> list[str]:
    """Return the list of policy violations for a commit message."""
    problems: list[str] = []
    if not lines or not lines[0].strip():
        return ["empty commit message"]
    subject = lines[0]
    if subject.startswith(("Merge ", "Revert ")):
        return problems
    if subject.startswith(("fixup!", "squash!", "WIP", "wip")):
        problems.append("temporary commit (fixup!/squash!/WIP) must not be recorded")
    if not SUBJECT_RE.match(subject):
        problems.append(
            f"subject must match '<type>(<scope>): <summary>' with type in {', '.join(TYPES)}"
        )
    if subject.endswith("."):
        problems.append("subject must not end with a period")
    if len(subject) > MAX_COLUMNS:
        problems.append(f"subject exceeds {MAX_COLUMNS} characters")
    if len(lines) > 1 and lines[1].strip():
        problems.append("second line must be blank")
    for number, line in enumerate(lines[1:], start=2):
        if len(line) > MAX_COLUMNS and "://" not in line:
            problems.append(f"line {number} exceeds {MAX_COLUMNS} characters")
    for number, line in enumerate(lines, start=1):
        if not line.isascii():
            problems.append(f"line {number} contains non-ASCII characters")
    for number, key in trailers(lines):
        if key not in ALLOWED_TRAILERS:
            problems.append(
                f"line {number}: trailer '{key}' is not allowed; "
                f"use only {', '.join(sorted(ALLOWED_TRAILERS))}"
            )
    return problems


def main(argv: list[str]) -> int:
    """Entry point: ``check_commit_msg.py <path-to-message-file>``."""
    if len(argv) != 2:
        print("usage: check_commit_msg.py <commit-message-file>", file=sys.stderr)
        return 2
    lines = message_lines(Path(argv[1]).read_text(encoding="utf-8", errors="replace"))
    problems = check(lines)
    for problem in problems:
        print(f"commit-msg: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
