"""The three local tools of the web-research team and of the single agent (E051).

They replace the hosted tools of the Magentic sample, so that every agent
searches the web pages saved for its question and not the live web. The
collection of one question holds the pages distributed with the SealQA
question (its gold pages and the results of a search), without duplicate
addresses, with identifiers ``D01``, ``D02``, ... assigned in increasing order
of the sha256 of the address. A page is cut into *parts*: consecutive windows
of 1,500 characters of its text, the last one possibly shorter.

- ``search_documents(query)``: Okapi BM25 over the parts of the collection
  (``k1`` = 1.5, ``b`` = 0.75, IDF = ln(1 + (N - n + 0.5) / (n + 0.5))); words
  are runs of letters and digits of the lowercased text without diacritics;
  the 5 parts with the highest positive score, ties broken by the smaller
  identifier and then the smaller part. Query words count as often as they
  occur in the query.
- ``read_document(doc_id, part)``: the parts ``part``, ``part + 1`` and
  ``part + 2`` that exist, in the same format.
- ``run_python(code)``: ``python3 -I`` in an empty temporary directory, with a
  reduced environment, ``PYTHONHASHSEED=0`` and a limit of 20 seconds; the exit
  status, the standard output and the standard error, cut at 4,000 characters
  in all.

No tool knows which page is a gold page. A decisive part, in the analysis, is
identified by the identifier of its page and its part number, as returned by
these tools.
"""

from __future__ import annotations

import math
import os
import re
import resource
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

PART_CHARS = 1500
TOP_K = 5
K1, B = 1.5, 0.75
CODE_TIMEOUT_S = 20
CODE_OUTPUT_CHARS = 4000
NO_MATCH = "No matching passage."
NO_SUCH = "No such document or part."
LIMIT_TEXT = "Tool call limit for this turn reached."
WORD = re.compile(r"[^\W_]+")
CODE_PYTHON_VARIABLE = "WEB_TEAM_CODE_PYTHON"
"""Environment variable that may name the interpreter used by ``run_python``."""
CLOSED_PROXY = "http://127.0.0.1:9"
"""Proxy address on a closed local port, set for the code run by ``run_python``."""

DESCRIPTIONS = {
    "search_documents": (
        "Search the fixed collection of saved web pages for this question. Returns up to 5 "
        "passages, each with a document id, part number, title, date and URL."
    ),
    "read_document": (
        "Read three consecutive parts of one saved web page, starting at the given part number. "
        "Use the document id shown by search_documents."
    ),
    "run_python": (
        "Run a short Python 3 program and return what it prints. No internet access. "
        "20 second limit."
    ),
}
"""Tool descriptions, as given to the model."""


def words(text: str) -> list[str]:
    """Return the words of a text: letters and digits, lowercased, without diacritics."""
    folded = unicodedata.normalize("NFKD", text.lower())
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return WORD.findall(folded)


@dataclass(frozen=True)
class Page:
    """One saved web page of a question.

    Attributes:
        id: Identifier in the collection (``D01``, ``D02``, ...).
        text: Text of the page as saved.
        title: Title of the page, possibly empty.
        date: Date of the page, possibly empty.
        url: Address of the page.
    """

    id: str
    text: str
    title: str = ""
    date: str = ""
    url: str = ""

    @classmethod
    def from_mapping(cls, item: Mapping[str, object]) -> Page:
        """Build a page from a mapping with ``id``, ``text`` and optional fields."""
        return cls(
            id=str(item["id"]),
            text=str(item.get("text") or ""),
            title=str(item.get("title") or ""),
            date=str(item.get("date") or ""),
            url=str(item.get("url") or ""),
        )


class DocIndex:
    """BM25 index over the 1,500-character parts of the saved pages of one question."""

    def __init__(self, pages: Sequence[Page]) -> None:
        """Index the parts of the given pages.

        Args:
            pages: The pages of the collection of one question.
        """
        self.pages = {p.id: p for p in pages}
        self.ids = sorted(self.pages)
        self.parts: list[tuple[str, int]] = []
        self.part_text: dict[tuple[str, int], str] = {}
        for page_id in self.ids:
            text = self.pages[page_id].text
            for k in range(1, self.n_parts(page_id) + 1):
                self.parts.append((page_id, k))
                self.part_text[(page_id, k)] = text[(k - 1) * PART_CHARS : k * PART_CHARS]
        self.term_counts = [Counter(words(self.part_text[p])) for p in self.parts]
        self.lengths = [sum(c.values()) for c in self.term_counts]
        self.n = len(self.parts)
        self.mean_length = (sum(self.lengths) / self.n) if self.n else 1.0
        document_frequency: Counter[str] = Counter()
        for counts in self.term_counts:
            document_frequency.update(counts.keys())
        self.idf = {
            t: math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            for t, df in document_frequency.items()
        }

    def n_parts(self, page_id: str) -> int:
        """Number of parts of a page (at least one, also for an empty page)."""
        return max(1, math.ceil(len(self.pages[page_id].text) / PART_CHARS))

    def block(self, page_id: str, k: int) -> str:
        """Render part ``k`` of a page with its header line."""
        page = self.pages[page_id]
        return (
            f"[{page_id}, part {k} of {self.n_parts(page_id)}] {page.title} | "
            f"{page.date or 'no date'} | {page.url}\n{self.part_text[(page_id, k)]}"
        )

    def score(self, query: str) -> list[tuple[float, str, int]]:
        """Return ``(score, page, part)`` for every part with a positive score, best first."""
        terms = [t for t in words(str(query)) if t in self.idf]
        scored: list[tuple[float, str, int]] = []
        for i, (page_id, k) in enumerate(self.parts):
            counts, length = self.term_counts[i], self.lengths[i]
            total = 0.0
            for t in terms:
                f = counts.get(t, 0)
                if f:
                    total += (
                        self.idf[t]
                        * f
                        * (K1 + 1)
                        / (f + K1 * (1 - B + B * length / self.mean_length))
                    )
            if total > 0:
                scored.append((-total, page_id, k))
        scored.sort()
        return [(-s, page_id, k) for s, page_id, k in scored]

    def search(self, query: str) -> str:
        """Return the 5 best parts for a query, or a fixed message when none matches."""
        top = self.score(query)[:TOP_K]
        return "\n\n".join(self.block(p, k) for _, p, k in top) if top else NO_MATCH

    def read(self, doc_id: object, part: object = 1) -> str:
        """Return three consecutive parts of a page, or a fixed message when it does not exist."""
        page_id = str(doc_id).strip().upper()
        try:
            k = int(part)  # type: ignore[call-overload]
        except (TypeError, ValueError):
            return NO_SUCH
        if page_id not in self.pages or k < 1 or k > self.n_parts(page_id):
            return NO_SUCH
        last = min(k + 2, self.n_parts(page_id))
        return "\n\n".join(self.block(page_id, j) for j in range(k, last + 1))


def _limits() -> None:  # pragma: no cover - runs in the child process
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (CODE_TIMEOUT_S + 1, CODE_TIMEOUT_S + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (50 << 20, 50 << 20))
    os.setsid()


def python3() -> str:
    """Return the interpreter for ``run_python``: the variable, the system one, or this one."""
    for candidate in (os.environ.get(CODE_PYTHON_VARIABLE, ""), "/usr/bin/python3", sys.executable):
        if candidate and Path(candidate).exists():
            return candidate
    return "python3"


def _text(stream: str | bytes | None) -> str:
    if isinstance(stream, bytes):
        return stream.decode(errors="replace")
    return stream or ""


def run_code(code: str) -> str:
    """Run Python code in an empty temporary directory.

    The machines of the collections allowed no network namespace, so the proxy
    variables point at a closed local port, which stops the HTTP clients of
    the standard library; raw sockets are not blocked.

    Args:
        code: The program.

    Returns:
        The exit status, the standard output and the standard error, cut at
        4,000 characters in all.
    """
    with tempfile.TemporaryDirectory(prefix="web-team-code-") as directory:
        path = Path(directory) / "main.py"
        path.write_text(str(code), encoding="utf-8")
        environment = {
            "PATH": "/usr/bin:/bin",
            "HOME": directory,
            "LANG": "C.UTF-8",
            "PYTHONHASHSEED": "0",
            "http_proxy": CLOSED_PROXY,
            "https_proxy": CLOSED_PROXY,
            "HTTP_PROXY": CLOSED_PROXY,
            "HTTPS_PROXY": CLOSED_PROXY,
            "ALL_PROXY": CLOSED_PROXY,
            "all_proxy": CLOSED_PROXY,
            "no_proxy": "",
        }
        try:
            result = subprocess.run(
                [python3(), "-I", str(path)],
                cwd=directory,
                env=environment,
                capture_output=True,
                text=True,
                timeout=CODE_TIMEOUT_S,
                preexec_fn=_limits,
                check=False,
            )
            status, out, err = f"exit code {result.returncode}", result.stdout, result.stderr
        except subprocess.TimeoutExpired as exc:
            status = f"timeout after {CODE_TIMEOUT_S} s"
            out, err = _text(exc.stdout), _text(exc.stderr)
    return f"[{status}]\nSTDOUT:\n{out}\nSTDERR:\n{err}"[:CODE_OUTPUT_CHARS]
