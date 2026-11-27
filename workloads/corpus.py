"""Immutable task inputs, separate reference labels, and audited corpus loading."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, cast

import pyarrow.parquet as parquet  # type: ignore[import-untyped]

HOTPOTQA_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
HOTPOTQA_SHA256 = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
HOTPOTQA_URL = (
    "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/"
    f"{HOTPOTQA_REVISION}/distractor/validation-00000-of-00001.parquet"
)


@dataclass(frozen=True)
class Document:
    """A source document retaining the corpus's sentence boundaries."""

    title: str
    sentences: tuple[str, ...]


@dataclass(frozen=True)
class Evidence:
    """A sentence coordinate in a named source document."""

    title: str
    sentence: int


@dataclass(frozen=True)
class Task:
    """Only the information the observed agents may receive."""

    id: str
    question: str
    documents: tuple[Document, ...]


@dataclass(frozen=True)
class Reference:
    """Outcome labels reserved for the evaluator, separate from agent inputs."""

    answer: str
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class CorpusCase:
    """A task paired with its evaluator labels and sampling stratum."""

    task: Task
    reference: Reference
    kind: Literal["bridge", "comparison"]


@dataclass(frozen=True)
class CorpusIssue:
    """An input rejected on structural grounds before any model execution."""

    row: int
    case_id: str
    reason: str


@dataclass(frozen=True)
class Corpus:
    """Eligible cases and a complete account of structural exclusions."""

    cases: tuple[CorpusCase, ...]
    issues: tuple[CorpusIssue, ...]
    source_sha256: str
    source_rows: int

    def audit(self) -> dict[str, object]:
        """Summarize eligibility without exposing reference answers."""
        return {
            "source_sha256": self.source_sha256,
            "source_rows": self.source_rows,
            "eligible_rows": len(self.cases),
            "excluded_rows": len(self.issues),
            "type_counts": dict(sorted(Counter(c.kind for c in self.cases).items())),
            "document_counts": dict(
                sorted(Counter(len(c.task.documents) for c in self.cases).items())
            ),
            "exclusions": [asdict(issue) for issue in self.issues],
        }


def _mapping(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be an object with string keys")
    return cast("dict[str, object]", value)


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return cast("list[object]", value)


def _sentences(value: object) -> tuple[str, ...]:
    items = _list(value, "document sentences")
    if not all(isinstance(item, str) for item in items):
        raise ValueError("document sentences must be strings")
    return tuple(cast("list[str]", items))


def parse_hotpotqa_row(value: object) -> CorpusCase:
    """Parse one Hugging Face HotpotQA row without repairing its labels.

    Args:
        value: A record from the pinned distractor validation split.

    Returns:
        Separate task input and evaluator reference, retaining original text.

    Raises:
        ValueError: A field is malformed or an evidence coordinate is invalid.
    """
    row = _mapping(value, "row")
    identifier = _string(row.get("id"), "id")
    question = _string(row.get("question"), "question")
    answer = _string(row.get("answer"), "answer")
    kind = row.get("type")
    if not isinstance(kind, str) or kind not in {"bridge", "comparison"}:
        raise ValueError("type must be bridge or comparison")
    context = _mapping(row.get("context"), "context")
    titles = _list(context.get("title"), "context.title")
    sentences = _list(context.get("sentences"), "context.sentences")
    if not titles or len(titles) != len(sentences):
        raise ValueError("context arrays must be nonempty and have equal lengths")
    documents = tuple(
        Document(
            _string(title, "document title"),
            _sentences(items),
        )
        for title, items in zip(titles, sentences, strict=True)
    )
    by_title = {d.title: d for d in documents}
    if len(by_title) != len(documents):
        raise ValueError("duplicate document titles")
    support = _mapping(row.get("supporting_facts"), "supporting_facts")
    support_titles = _list(support.get("title"), "supporting_facts.title")
    support_indices = _list(support.get("sent_id"), "supporting_facts.sent_id")
    if not support_titles or len(support_titles) != len(support_indices):
        raise ValueError("support arrays must be nonempty and have equal lengths")
    evidence: list[Evidence] = []
    for title, index in zip(support_titles, support_indices, strict=True):
        title = _string(title, "support title")
        if not isinstance(index, int) or isinstance(index, bool):
            raise ValueError("support index must be an integer")
        if title not in by_title or not 0 <= index < len(by_title[title].sentences):
            raise ValueError(f"invalid support coordinate: {title!r}, sentence {index}")
        evidence.append(Evidence(title, index))
    return CorpusCase(
        Task(identifier, question, documents),
        Reference(answer, tuple(evidence)),
        cast("Literal['bridge', 'comparison']", kind),
    )


def load_hotpotqa(path: Path, *, expected_sha256: str = HOTPOTQA_SHA256) -> Corpus:
    """Load a pinned release and account for every structurally invalid row.

    Fewer than ten context paragraphs is allowed; documents are never padded.
    Duplicate identifiers invalidate the source rather than being deduplicated.

    Args:
        path: Local Parquet file downloaded from the release.
        expected_sha256: Required source hash, overridable for fixture files.

    Returns:
        Eligible cases plus all exclusions and the source fingerprint.

    Raises:
        ValueError: The file hash differs or identifiers are duplicated.
    """
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"corpus hash mismatch: expected {expected_sha256}, got {digest}")
    values: list[object] = parquet.read_table(path).to_pylist()
    cases: list[CorpusCase] = []
    issues: list[CorpusIssue] = []
    identifiers: set[str] = set()
    for index, value in enumerate(values):
        identifier = (
            str(value.get("id", f"row:{index}")) if isinstance(value, dict) else f"row:{index}"
        )
        if identifier in identifiers:
            raise ValueError(f"duplicate corpus identifier: {identifier}")
        identifiers.add(identifier)
        try:
            cases.append(parse_hotpotqa_row(value))
        except ValueError as error:
            issues.append(CorpusIssue(index, identifier, str(error)))
    return Corpus(tuple(cases), tuple(issues), digest, len(values))
