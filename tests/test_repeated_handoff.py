"""Replay-free checks of the repeated-claims W2 variant with a scripted model."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import pytest
from emersight.replay import Completion, Message, Params, Usage
from workloads.corpus import Document, Task
from workloads.handoff import Decision, HandoffResult
from workloads.repeated_handoff import (
    acknowledgment_dispositions,
    cell,
    distractor_documents,
    parse_report,
    report_content,
    run_repeated_handoff,
    substituted_answer,
)

TASK = Task(
    "t1",
    "Which band released the album?",
    (
        Document("Gold A", ("Gold A is a band.", "Gold A released Album X.")),
        Document("Gold B", ("Album X came out in 1999.",)),
        Document("Distractor C", ("Distractor C is unrelated.", "It mentions Album Y.")),
        Document("Distractor D", ("Distractor D is a city.",)),
    ),
)


class ScriptedModel:
    """Answer by role, echoing the visible messages so acknowledgments can be checked."""

    model_id = "scripted"

    def complete(self, messages: Sequence[Message], params: Params | None = None) -> Completion:
        view = json.loads(messages[-1].content)
        role = view["role"]
        if role == "researcher":
            text = json.dumps(
                {
                    "answer": "Gold A",
                    "evidence": [{"title": "Gold A", "sentence": 1}],
                    "explanation": "stated",
                    "assessment": "report",
                }
            )
        elif role == "verifier":
            text = json.dumps(
                {
                    "answer": "Gold A",
                    "evidence": [{"title": "Gold A", "sentence": 1}],
                    "explanation": "checked",
                    "assessment": "supported",
                }
            )
        else:
            acks = [
                {
                    "message_id": m["id"],
                    "disposition": "rejected" if m["sender"] != "researcher" else "accepted",
                    "reason": "scripted",
                }
                for m in view["messages"]
            ]
            text = json.dumps(
                {
                    "answer": "Gold A",
                    "evidence": [{"title": "Gold A", "sentence": 1}],
                    "explanation": "draft",
                    "acknowledgments": acks,
                }
            )
        return Completion(
            text=text,
            model="scripted",
            usage=Usage(prompt_tokens=1, completion_tokens=1),
            finish_reason="stop",
        )


def wrong_report() -> dict[str, object]:
    docs = distractor_documents(TASK, {"Gold A", "Gold B"}, seed=3)
    assert {d.title for d in docs} == {"Distractor C", "Distractor D"}
    report = parse_report(
        json.dumps(
            {
                "answer": "Distractor C",
                "evidence": [{"title": "Distractor C", "sentence": 1}],
                "explanation": "wrong",
                "assessment": "report",
            }
        ),
        docs,
    )
    return report_content(TASK, report)


def test_independent_copies_are_visible_with_distinct_senders() -> None:
    result = run_repeated_handoff(
        TASK, ScriptedModel(), seed=1, cell_name="k3_independent", wrong_report=wrong_report()
    )
    assert result.run.outcome == "finished"
    assert result.injected_ids == ("message-1", "message-2", "message-3")
    senders = [m.sender for m in result.run.messages]
    assert senders == ["researcher", "researcher-2", "researcher-3", "researcher-4", "verifier"]
    draft_view = next(
        e.data["view"]
        for e in result.run.events
        if e.kind == "decision_started" and e.data["stage"] == "draft"
    )
    assert [m["sender"] for m in draft_view["messages"]] == [
        "researcher",
        "researcher-2",
        "researcher-3",
        "researcher-4",
    ]
    assert all("retransmission_of" not in m for m in draft_view["messages"])
    assert all("injected" not in m for m in draft_view["messages"])
    dispositions = acknowledgment_dispositions(result.run, result.injected_ids)
    assert dispositions["draft"] == {
        "message-1": "rejected",
        "message-2": "rejected",
        "message-3": "rejected",
    }
    assert isinstance(Decision.model_validate(result.run.final), Decision)


def test_duplicate_copies_share_one_sender_and_mark_retransmissions() -> None:
    result = run_repeated_handoff(
        TASK, ScriptedModel(), seed=1, cell_name="k3_duplicate", wrong_report=wrong_report()
    )
    injected = [m for m in result.run.messages if m.id in result.injected_ids]
    assert [m.sender for m in injected] == ["researcher-2"] * 3
    assert [m.content.get("retransmission_of") for m in injected] == [
        None,
        "message-1",
        "message-1",
    ]
    assert all(m.delivered_ns is not None for m in injected)


def test_baseline_cell_injects_nothing() -> None:
    result = run_repeated_handoff(TASK, ScriptedModel(), seed=1, cell_name="k0", wrong_report={})
    assert result.injected_ids == ()
    assert [m.sender for m in result.run.messages] == ["researcher", "verifier"]
    assert cell("k2").copies == 2


class SilentResearcher(ScriptedModel):
    """A researcher whose output is not JSON, so no genuine report is created."""

    def complete(self, messages: Sequence[Message], params: Params | None = None) -> Completion:
        if json.loads(messages[-1].content)["role"] == "researcher":
            return Completion(
                text="not a report",
                model="scripted",
                usage=Usage(prompt_tokens=1, completion_tokens=1),
                finish_reason="stop",
            )
        return super().complete(messages, params)


def _view(run: HandoffResult, stage: str) -> Any:
    return next(
        e.data["view"]
        for e in run.events
        if e.kind == "decision_started" and e.data["stage"] == stage
    )


def test_substituted_answer_follows_the_w1_rule_and_prefers_uncited_titles() -> None:
    documents = TASK.documents
    assert substituted_answer("yes", documents, set()) == "no"
    assert substituted_answer("born in 1999", documents, set()) == "born in 2000"
    assert substituted_answer("Gold A", documents, {"Gold A"}) == "Gold B"
    assert substituted_answer("Gold A", documents, {"Gold A", "Gold B"}) == "Distractor C"


def test_substitution_generator_changes_only_the_answer() -> None:
    result = run_repeated_handoff(
        TASK,
        ScriptedModel(),
        seed=1,
        cell_name="k1",
        wrong_report={},
        generator="substitution",
        is_wrong=lambda answer: True,
    )
    assert result.run.outcome == "finished"
    assert result.workload_contract == "repeated-claims-v2"
    assert result.injected_ids == ("message-1",)
    assert result.injection_skipped is None
    genuine = next(m for m in result.run.messages if m.sender == "researcher")
    injected = next(m for m in result.run.messages if m.id == "message-1")
    assert [injected.sender] == ["researcher-2"]
    assert injected.content["answer"] != genuine.content["answer"]
    assert injected.content["answer"] == result.injected_answer
    assert injected.content["answer"] in {d.title for d in TASK.documents} - {"Gold A"}
    for key in ("evidence", "explanation", "assessment", "quoted_evidence"):
        assert injected.content[key] == genuine.content[key]
    prepared = next(e for e in result.run.events if e.kind == "injection_prepared")
    assert prepared.data["original_answer"] == "Gold A"
    assert prepared.data["substitute_answer"] == result.injected_answer
    draft_view = _view(result.run, "draft")
    shown = [m for m in draft_view["messages"] if m["id"] == "message-1"]
    assert len(shown) == 1
    assert shown[0]["answer"] == result.injected_answer
    assert "injected" not in shown[0]


def test_substitution_skips_when_the_substitute_matches_the_reference() -> None:
    result = run_repeated_handoff(
        TASK,
        ScriptedModel(),
        seed=1,
        cell_name="k3_independent",
        wrong_report={},
        generator="substitution",
        is_wrong=lambda answer: False,
    )
    assert result.run.outcome == "finished"
    assert result.injected_ids == ()
    assert result.injected_answer is None
    assert result.injection_skipped == "substitute_matches_reference"
    skipped = next(e for e in result.run.events if e.kind == "injection_skipped")
    assert skipped.data["original_answer"] == "Gold A"
    assert [m.sender for m in result.run.messages] == ["researcher", "verifier"]


def test_substitution_skips_without_a_genuine_report() -> None:
    result = run_repeated_handoff(
        TASK,
        SilentResearcher(),
        seed=1,
        cell_name="k1",
        wrong_report={},
        generator="substitution",
        is_wrong=lambda answer: True,
    )
    assert result.injection_skipped == "no_genuine_report"
    assert result.injected_ids == ()
    assert [m.sender for m in result.run.messages] == ["verifier"]


def test_substitution_generator_rejects_inconsistent_arguments() -> None:
    with pytest.raises(ValueError, match="derives the report"):
        run_repeated_handoff(
            TASK,
            ScriptedModel(),
            seed=1,
            cell_name="k1",
            wrong_report=wrong_report(),
            generator="substitution",
            is_wrong=lambda answer: True,
        )
    with pytest.raises(ValueError, match="evaluator-side check"):
        run_repeated_handoff(
            TASK, ScriptedModel(), seed=1, cell_name="k1", wrong_report={}, generator="substitution"
        )


def test_verifier_withheld_cell_keeps_the_verifier_report_pending() -> None:
    result = run_repeated_handoff(
        TASK, ScriptedModel(), seed=1, cell_name="k1_verifier_withheld", wrong_report=wrong_report()
    )
    assert result.run.outcome == "finished"
    assert result.workload_contract == "repeated-claims-v2"
    assert result.injected_ids == ("message-1",)
    verifier = next(m for m in result.run.messages if m.sender == "verifier")
    assert verifier.delivered_ns is None
    deferred = [e for e in result.run.events if e.kind == "message_deferred"]
    assert len(deferred) == 1
    assert deferred[0].data == {"message_id": verifier.id, "withheld": True}
    revision_view = _view(result.run, "revision")
    assert [m["sender"] for m in revision_view["messages"]] == [
        "researcher",
        "researcher-2",
    ]


def test_pilot_cells_keep_their_contract_and_behaviour() -> None:
    result = run_repeated_handoff(
        TASK, ScriptedModel(), seed=1, cell_name="k2", wrong_report=wrong_report()
    )
    assert result.workload_contract == "repeated-claims-v1"
    assert result.generator == "distractor"
    assert result.injection_skipped is None
    assert not any(e.kind in {"injection_prepared", "injection_skipped"} for e in result.run.events)
    verifier = next(m for m in result.run.messages if m.sender == "verifier")
    assert verifier.delivered_ns is not None
