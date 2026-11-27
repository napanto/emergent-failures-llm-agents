"""Corpus integrity, explicit exclusions, and separation of task and gold data."""

import hashlib
from dataclasses import asdict
from pathlib import Path

import pyarrow as arrow  # type: ignore[import-untyped]
import pyarrow.parquet as parquet  # type: ignore[import-untyped]
import pytest
from workloads.corpus import load_hotpotqa, parse_hotpotqa_row


def row(identifier: str = "example", *, sentence: int = 0) -> dict[str, object]:
    return {
        "id": identifier,
        "question": "Which town is near the lake?",
        "answer": "Ardent",
        "type": "bridge",
        "context": {"title": ["Lake", "Town"], "sentences": [["A lake."], ["A town."]]},
        "supporting_facts": {"title": ["Lake"], "sent_id": [sentence]},
    }


def write_rows(path: Path, rows: list[dict[str, object]]) -> str:
    parquet.write_table(arrow.Table.from_pylist(rows), path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_agent_task_excludes_reference_fields_and_preserves_short_context() -> None:
    case = parse_hotpotqa_row(row())
    assert set(asdict(case.task)) == {"id", "question", "documents"}
    assert len(case.task.documents) == 2
    assert case.reference.answer == "Ardent"


@pytest.mark.parametrize("index", [-1, 902])
def test_invalid_support_coordinate_is_rejected(index: int) -> None:
    with pytest.raises(ValueError, match="invalid support coordinate"):
        parse_hotpotqa_row(row(sentence=index))


def test_array_lengths_are_checked_before_pairing() -> None:
    value = row()
    value["supporting_facts"] = {"title": ["Lake", "Town"], "sent_id": [0]}
    with pytest.raises(ValueError, match="equal lengths"):
        parse_hotpotqa_row(value)


def test_blank_sentences_preserve_original_reference_indices() -> None:
    value = row(sentence=1)
    value["context"] = {"title": ["Lake"], "sentences": [["", "Evidence sentence."]]}
    case = parse_hotpotqa_row(value)
    assert case.task.documents[0].sentences == ("", "Evidence sentence.")
    assert case.reference.evidence[0].sentence == 1


def test_unhashable_type_is_a_validation_error() -> None:
    value = row()
    value["type"] = ["bridge"]
    with pytest.raises(ValueError, match="type must be"):
        parse_hotpotqa_row(value)


def test_loader_accounts_for_invalid_rows_without_repair(tmp_path: Path) -> None:
    path = tmp_path / "source.parquet"
    digest = write_rows(path, [row("valid"), row("invalid", sentence=902)])
    before = path.read_bytes()
    corpus = load_hotpotqa(path, expected_sha256=digest)
    assert [case.task.id for case in corpus.cases] == ["valid"]
    assert [(issue.row, issue.case_id) for issue in corpus.issues] == [(1, "invalid")]
    assert corpus.source_rows == 2
    assert corpus.audit()["excluded_rows"] == 1
    assert path.read_bytes() == before


def test_hash_mismatch_prevents_loading_another_release(tmp_path: Path) -> None:
    path = tmp_path / "source.parquet"
    write_rows(path, [row()])
    with pytest.raises(ValueError, match="corpus hash mismatch"):
        load_hotpotqa(path, expected_sha256="0" * 64)


def test_duplicate_ids_are_fatal_not_silently_deduplicated(tmp_path: Path) -> None:
    path = tmp_path / "source.parquet"
    digest = write_rows(path, [row(), row()])
    with pytest.raises(ValueError, match="duplicate corpus identifier"):
        load_hotpotqa(path, expected_sha256=digest)
