"""Local search and page reading of the gpt-6.1-terra collection, over its page package.

A cleaned copy of the search module of that collection. The tools are those
of :mod:`workloads.web_tools`: for the same question and the same arguments,
``search_documents`` and ``read_document`` give the same text as in the main
collection. One index per question, built from ``docs/NNN.json`` of the
package (:mod:`build_package`).

``run_python`` has the same contract and output format as in the main
collection (exit status, standard output and error, cut at 4,000 characters;
20 seconds; ``python3 -I``, ``PYTHONHASHSEED`` 0, empty working directory), but
runs inside bubblewrap with no network and no access to any file of the host
other than ``/usr``, because the collection ran on a machine that was not
disposable. The visible text format is the same.

At load the package is checked against its ``MANIFEST.sha256`` (every file)
and must hold exactly the questions listed in its ``data.json``; a question
outside them is refused.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from workloads import web_tools

BWRAP = "/usr/bin/bwrap"

TOOL_SCHEMAS = [
    {
        "type": "function",
        "name": "search_documents",
        "description": web_tools.DESCRIPTIONS["search_documents"],
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "read_document",
        "description": web_tools.DESCRIPTIONS["read_document"],
        "parameters": {
            "type": "object",
            "properties": {"doc_id": {"type": "string"}, "part": {"type": "integer"}},
            "required": ["doc_id", "part"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "run_python",
        "description": web_tools.DESCRIPTIONS["run_python"],
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
            "additionalProperties": False,
        },
    },
]
"""Function-calling schemas of the three tools, for a client that sends them itself."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Package:
    """The three tools over the page package; indexes are built on first use, one per question."""

    def __init__(self, package: Path) -> None:
        """Check the package against its manifest and read its questions.

        Args:
            package: Folder written by ``build_package.py``.

        Raises:
            RuntimeError: If a file differs from the manifest or the questions differ.
        """
        self.root = Path(package).resolve()
        bad, listed = [], set()
        for line in (self.root / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
            want, rel = line.split("  ", 1)
            listed.add(rel)
            if _sha(self.root / rel) != want:
                bad.append(rel)
        present = {str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file()} - {
            "MANIFEST.sha256"
        }
        if bad or present != listed:
            raise RuntimeError(
                f"package differs from its manifest: {bad[:3]} changed, "
                f"{sorted(present ^ listed)[:3]} extra or missing"
            )
        self.info = json.loads((self.root / "data.json").read_text(encoding="utf-8"))
        lines = (self.root / "questions.jsonl").read_text(encoding="utf-8").splitlines()
        self.questions = {
            json.loads(x)["index"]: json.loads(x)["question"] for x in lines if x.strip()
        }
        if sorted(self.questions) != self.info["questions"]:
            raise RuntimeError("package questions are not those of data.json")
        self._indexes: dict[int, web_tools.DocIndex] = {}

    def question(self, index: int) -> str:
        """Return the text of a question."""
        return self.questions[int(index)]

    def docs_sha256(self, index: int) -> str:
        """Return the digest of the page list of a question, as recorded in a run."""
        i = int(index)
        if i not in self.questions:
            raise KeyError(f"question {i} is not in the package")
        return str(self.info["per_question"][str(i)]["docs_sha256"])

    def index(self, index: int) -> web_tools.DocIndex:
        """Return the search index of a question."""
        i = int(index)
        if i not in self.questions:
            raise KeyError(f"question {i} is not in the package")
        if i not in self._indexes:
            data = json.loads((self.root / "docs" / f"{i:03d}.json").read_text(encoding="utf-8"))
            self._indexes[i] = web_tools.DocIndex(
                [web_tools.Page.from_mapping(d) for d in data["docs"]]
            )
        return self._indexes[i]

    def search(self, index: int, query: str) -> str:
        """Search the pages of a question."""
        return self.index(index).search(query)

    def read(self, index: int, doc_id: object, part: object = 1) -> str:
        """Read three consecutive parts of a page of a question."""
        return self.index(index).read(doc_id, part)

    @staticmethod
    def run_python(code: str) -> str:
        """Run a short Python program in the sandbox."""
        return run_code_sandboxed(code)

    def call(self, index: int, name: str, arguments: dict[str, Any]) -> str:
        """Dispatch one tool call by name with its parsed JSON arguments."""
        if name == "search_documents":
            return self.search(index, arguments.get("query", ""))
        if name == "read_document":
            return self.read(index, arguments.get("doc_id", ""), arguments.get("part", 1))
        if name == "run_python":
            return self.run_python(arguments.get("code", ""))
        raise KeyError(f"unknown tool {name}")


def _limits() -> None:  # pragma: no cover - runs in the child process
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    limit = web_tools.CODE_TIMEOUT_S + 1
    resource.setrlimit(resource.RLIMIT_CPU, (limit, limit))
    resource.setrlimit(resource.RLIMIT_FSIZE, (50 << 20, 50 << 20))
    os.setsid()


def _text(stream: str | bytes | None) -> str:
    if isinstance(stream, bytes):
        return stream.decode(errors="replace")
    return stream or ""


def run_code_sandboxed(code: str) -> str:
    """Run Python code inside bubblewrap: no network, only /usr read-only, an empty directory as /w.

    Returns:
        The exit status, the standard output and the standard error, cut at
        4,000 characters in all, in the format of :func:`workloads.web_tools.run_code`.
    """
    timeout = web_tools.CODE_TIMEOUT_S
    with tempfile.TemporaryDirectory(prefix="web-team-code-") as directory:
        (Path(directory) / "main.py").write_text(str(code), encoding="utf-8")
        command = [
            BWRAP, "--unshare-all", "--die-with-parent", "--new-session",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib64", "/lib64",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/bin", "/bin",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--bind", directory, "/w", "--chdir", "/w", "--clearenv",
            "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/w",
            "--setenv", "LANG", "C.UTF-8", "--setenv", "PYTHONHASHSEED", "0",
            "/usr/bin/python3", "-I", "/w/main.py",
        ]  # fmt: skip
        try:
            result = subprocess.run(
                command,
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=timeout,
                preexec_fn=_limits,
                check=False,
            )
            status, out, err = f"exit code {result.returncode}", result.stdout, result.stderr
        except subprocess.TimeoutExpired as exc:
            status = f"timeout after {timeout} s"
            out, err = _text(exc.stdout), _text(exc.stderr)
    return f"[{status}]\nSTDOUT:\n{out}\nSTDERR:\n{err}"[: web_tools.CODE_OUTPUT_CHARS]
