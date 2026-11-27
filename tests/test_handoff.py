"""Delivery, evidence availability, reconciliation and deterministic replay contracts."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from emersight.model import SpanKind
from emersight.replay import (
    Cache,
    CachedModel,
    Completion,
    Message,
    ModelCallError,
    Params,
    ScriptedModel,
)
from evaluation.handoff_identity import SyntheticExecution, synthetic_manifest_identity
from evaluation.handoff_study import Manifest, Trial, execute_trial, make_trials, measure_run
from evaluation.research_recording import CallJournal
from workloads.corpus import CorpusCase, Document, Evidence, Reference, Task
from workloads.handoff import Condition, HandoffResult, run_handoff
from workloads.handoff_policy import (
    LOCATIONS,
    Policy,
    SyncProposal,
    SyncRule,
    compile_proposal,
    static_policy,
)

TASK = Task("handoff-fixture", "How many units?", (Document("Alpha", ("There are 10 units.",)),))
CASE = CorpusCase(TASK, Reference("10", (Evidence("Alpha", 0),)), "bridge")


def response(messages: Sequence[Message]) -> str:
    view = json.loads(messages[-1].content)
    answer = {
        "answer": "10",
        "evidence": [{"title": "Alpha", "sentence": 0}],
        "explanation": "The provided sentence states 10 units.",
    }
    if view["role"] == "planner":
        answer["acknowledgments"] = [
            {"message_id": m["id"], "disposition": "accepted", "reason": "Matches source."}
            for m in view["messages"]
        ]
    else:
        answer["assessment"] = "report" if view["role"] == "researcher" else "supported"
    return json.dumps(answer)


def run(
    policy: Policy,
    *,
    condition: Condition = "control",
    choose: Callable[[Sequence[Message]], str] = response,
) -> HandoffResult:
    return run_handoff(TASK, ScriptedModel(choose), seed=0, policy=policy, condition=condition)


def views(result: HandoffResult) -> list[dict[str, Any]]:
    return [e.data["view"] for e in result.events if e.kind == "decision_started"]


def test_delayed_report_is_absent_until_real_delivery_and_never_leaks_to_self_check() -> None:
    none = run(static_policy("none", ()), condition="deferred_research")
    check = run(static_policy("check", LOCATIONS, self_check=True), condition="deferred_research")
    synced = run(static_policy("all", LOCATIONS), condition="deferred_research")
    for result in (none, check):
        assert result.messages[0].delivered_ns is None
        assert all(
            not any(m["sender"] == "researcher" for m in view["messages"])
            for view in views(result)
            if view["role"] == "planner"
        )
    assert synced.messages[0].delivered_ns is not None
    assert synced.messages[0].delivered_ns >= synced.messages[0].created_ns
    first_planner = next(v for v in views(synced) if v["role"] == "planner")
    assert first_planner["messages"][0]["sender"] == "researcher"
    assert first_planner["messages"][0]["quoted_evidence"][0]["text"] == "There are 10 units."
    assert measure_run(none, CASE)["messages_pending"] == 1
    assert measure_run(synced, CASE)["messages_pending"] == 0


def test_all_candidate_sync_and_self_check_have_equal_extra_call_allowance() -> None:
    plain = run(static_policy("none", ()))
    synchronized = run(static_policy("all", LOCATIONS))
    self_check = run(static_policy("check", LOCATIONS, self_check=True))
    assert measure_run(plain, CASE)["calls_attempted"] == 4
    for result in (synchronized, self_check):
        measured = measure_run(result, CASE)
        assert measured["calls_attempted"] == 7
        assert measured["activations"] == 3
        assert measured["answer_em"] == measured["evidence_em"] == 1.0
        assert measured["harmful_misalignment"] is None


def test_sync_accepts_reasoned_rejection_but_rejects_omitted_receipts() -> None:
    def reject(messages: Sequence[Message]) -> str:
        value = json.loads(response(messages))
        if "acknowledgments" in value:
            for acknowledgment in value["acknowledgments"]:
                acknowledgment["disposition"] = "rejected"
                acknowledgment["reason"] = "Peer inference is not supported by this sentence."
        return json.dumps(value)

    result = run(static_policy("final", ("final_commit",)), choose=reject)
    assert measure_run(result, CASE)["invalid_outputs"] == 0
    assert result.final is not None
    assert result.final["acknowledgments"][0]["disposition"] == "rejected"

    def omit(messages: Sequence[Message]) -> str:
        value = json.loads(response(messages))
        if json.loads(messages[-1].content)["stage"] == "reconcile":
            value["acknowledgments"] = []
        return json.dumps(value)

    omitted = run(static_policy("final", ("final_commit",)), choose=omit)
    assert measure_run(omitted, CASE)["invalid_outputs"] == 1
    assert omitted.final is not None
    assert [e.data["valid"] for e in omitted.events if e.kind == "intervention_finished"] == [False]


def test_anchoring_is_an_instruction_not_a_guaranteed_error() -> None:
    result = run(static_policy("none", ()), condition="anchoring_pressure")
    assert measure_run(result, CASE)["answer_em"] == 1.0
    revision = next(
        e for e in result.events if e.kind == "decision_started" and e.data["stage"] == "revision"
    )
    assert "Retain the current draft" in revision.data["instructions"]
    assert revision.data["view"]["messages"][-1]["sender"] == "verifier"
    assert "condition" not in json.dumps(revision.data["view"])


def test_invalid_and_truncated_outputs_are_retained_without_hidden_repair() -> None:
    invalid = run(static_policy("none", ()), choose=lambda _: "{not JSON}")
    assert invalid.outcome == "no_valid_draft"
    assert measure_run(invalid, CASE)["invalid_outputs"] == 4
    assert measure_run(invalid, CASE)["answer_em"] == 0

    class Truncated:
        model_id = "fixture"

        def complete(self, messages: Sequence[Message], params: Params | None = None) -> Completion:
            return Completion(text=response(messages), model=self.model_id, finish_reason="length")

    truncated = run_handoff(TASK, Truncated(), seed=0, policy=static_policy("none", ()))
    assert truncated.final is None
    assert all(
        "output_truncated" in e.data["error"]
        for e in truncated.events
        if e.kind == "invalid_output"
    )


def test_unknown_acknowledgments_and_unseen_evidence_are_rejected() -> None:
    def malicious(messages: Sequence[Message]) -> str:
        value = json.loads(response(messages))
        if "acknowledgments" in value:
            value["acknowledgments"] = [
                {"message_id": "future-report", "disposition": "accepted", "reason": "Assumed"}
            ]
        else:
            value["evidence"][0]["sentence"] = 99
        return json.dumps(value)

    result = run(static_policy("none", ()), choose=malicious)
    assert result.final is None
    assert not result.messages
    assert measure_run(result, CASE)["invalid_outputs"] == 4


def test_replay_matches_application_effects_and_current_draft_versions(tmp_path: Path) -> None:
    cache = Cache(tmp_path / "cache")
    policy = static_policy("final", ("final_commit",))
    first = run_handoff(TASK, CachedModel(ScriptedModel(response), cache), seed=2, policy=policy)
    replay = run_handoff(
        TASK, CachedModel(ScriptedModel(response), cache, replay_only=True), seed=2, policy=policy
    )
    assert first.effects() == replay.effects()
    assert any(s.kind == SpanKind.MEMORY_READ for s in first.spans)
    decisions = views(first)
    assert decisions[1]["draft_version"] == 0
    assert decisions[2]["draft_version"] == 1
    assert decisions[3]["draft_version"] == 1
    assert decisions[4]["draft_version"] == 2


def test_transport_failure_keeps_partial_messages_and_no_final() -> None:
    class Fails:
        model_id = "fixture"
        calls = 0

        def complete(self, messages: Sequence[Message], params: Params | None = None) -> Completion:
            self.calls += 1
            if self.calls == 2:
                raise ModelCallError("transport_timeout")
            return Completion(text=response(messages), model=self.model_id)

    result = run_handoff(TASK, Fails(), seed=0, policy=static_policy("none", ()))
    assert result.outcome == "backend_error"
    assert result.final is None
    assert len(result.messages) == 1
    assert measure_run(result, CASE)["calls_attempted"] == 2
    assert not measure_run(result, CASE)["usage_complete"]


def test_frozen_proposal_validates_development_hash_and_event_provenance() -> None:
    from evaluation.recording import digest

    evidence = '{"events":[{"id":"development-1"}]}'
    value = {
        "development_sha256": digest(evidence),
        "rules": [
            {
                "location": "review_handoff",
                "participants": ["planner", "researcher", "verifier"],
                "rationale": "Review follows the draft.",
                "supporting_events": ["development-1"],
            }
        ],
        "limitations": "Development observations only.",
    }
    proposal = SyncProposal.model_validate(value)
    compiled = compile_proposal(proposal, evidence, {"development-1"})
    assert compiled.proposal_sha256 is not None
    with pytest.raises(ValueError, match="hash differs"):
        compile_proposal(proposal, "other evidence", {"development-1"})
    with pytest.raises(ValueError, match="unavailable"):
        compile_proposal(proposal, evidence, set())
    conditional = proposal.model_copy(
        update={"rules": (proposal.rules[0].model_copy(update={"trigger": "pending_messages"}),)}
    )
    with pytest.raises(ValueError, match="static activation"):
        compile_proposal(conditional, evidence, {"development-1"})
    with pytest.raises(ValueError, match="duplicate"):
        Policy(name="duplicate", rules=(proposal.rules[0], proposal.rules[0]))


def test_manifest_rejects_test_leakage_and_insufficient_repeats() -> None:
    trials = make_trials(
        [TASK.id, "task-1", "task-2", "task-3", "task-4"],
        range(10),
        ["control"],
        [static_policy("none", ())],
        order_seed=4,
        random_budget=1,
        deployment_ids=("synthetic-unit",),
    )
    settings: dict[str, Any] = {
        "model": "qwen3.6-35b-a3b-b10920-q4",
        "corpus_sha256": "0" * 64,
        "source_commit": "1" * 40,
        "order_seed": 4,
        "development_task_ids": (TASK.id, "task-1", "task-2", "task-3", "task-4"),
    }
    manifest = Manifest(
        **synthetic_manifest_identity(), phase="development", trials=trials, **settings
    )
    assert len(manifest.trials) == 100
    with pytest.raises(ValueError, match="overlap"):
        Manifest(**synthetic_manifest_identity(), phase="held_out", trials=trials, **settings)
    with pytest.raises(ValueError, match="ten seeds"):
        Manifest(
            **synthetic_manifest_identity(), phase="development", trials=trials[:1], **settings
        )
    assert trials == make_trials(
        [TASK.id, "task-1", "task-2", "task-3", "task-4"],
        range(10),
        ["control"],
        [static_policy("none", ())],
        order_seed=4,
        random_budget=1,
        deployment_ids=("synthetic-unit",),
    )


def test_recorded_driver_preserves_fresh_artifacts_and_verifies_without_overwrite(
    tmp_path: Path,
) -> None:
    from tests.test_research_recording import backend

    sent: list[dict[str, Any]] = []
    local = backend(sent, choose=response)
    journal = CallJournal(tmp_path / "calls.sqlite")
    trial = Trial(
        id="trial-0",
        task_id=TASK.id,
        deployment_id="synthetic-unit",
        seed=0,
        condition="control",
        policy=static_policy("none", ()),
    )
    record = execute_trial(
        trial,
        CASE,
        journal,
        artifact_root=tmp_path / "runs",
        execution=SyntheticExecution(),
        backend=local,
        max_output_tokens=2048,
    )
    original = (tmp_path / "runs/trial-0/result.json").read_bytes()
    assert record["measurements"]["calls_attempted"] == len(sent) == 4
    assert sent[0]["max_tokens"] == 2048
    replay = execute_trial(
        trial,
        CASE,
        journal,
        artifact_root=tmp_path / "runs",
        execution=SyntheticExecution(),
        backend=None,
        max_output_tokens=2048,
        replay=True,
    )
    assert replay["matched"]
    assert len(sent) == 4
    assert original == (tmp_path / "runs/trial-0/result.json").read_bytes()
    with pytest.raises(ValueError, match="already has"):
        execute_trial(
            trial,
            CASE,
            journal,
            artifact_root=tmp_path / "runs",
            execution=SyntheticExecution(),
            backend=local,
            max_output_tokens=2048,
        )
    local.close()


def test_failed_synchronization_call_retains_the_current_draft_and_is_not_retried() -> None:
    class FailsOnce:
        model_id = "fixture"
        calls = 0

        def complete(self, messages: Sequence[Message], params: Params | None = None) -> Completion:
            self.calls += 1
            if self.calls == 5:
                raise ModelCallError("transport_timeout")
            return Completion(text=response(messages), model=self.model_id)

    model = FailsOnce()
    result = run_handoff(TASK, model, seed=0, policy=static_policy("final", ("final_commit",)))
    assert result.outcome == "finished"
    assert result.final is not None
    assert result.final["answer"] == "10"
    assert model.calls == 5
    assert measure_run(result, CASE)["call_errors"] == 1
    assert [e.data["valid"] for e in result.events if e.kind == "intervention_finished"] == [False]


def test_new_sampling_contract_is_recorded_and_seed_changes_document_order(tmp_path: Path) -> None:
    from evaluation.handoff_study import Sampling

    from tests.test_research_recording import backend

    sent: list[dict[str, Any]] = []
    local = backend(sent, choose=response)
    trial = Trial(
        id="sampled",
        task_id=TASK.id,
        deployment_id="synthetic-unit",
        seed=7,
        condition="control",
        policy=static_policy("none", ()),
    )
    settings = Sampling(temperature=0.7, top_k=40, top_p=0.95)
    recorded = execute_trial(
        trial,
        CASE,
        CallJournal(tmp_path / "calls.sqlite"),
        artifact_root=tmp_path / "runs",
        execution=SyntheticExecution(),
        backend=local,
        max_output_tokens=3072,
        sampling=settings,
    )
    assert recorded["sampling"] == settings.model_dump(mode="json")
    assert {
        (r["temperature"], r["top_k"], r["top_p"], r["seed"], r["max_tokens"]) for r in sent
    } == {(0.7, 40, 0.95, 7, 3072)}
    local.close()
    varied = Task(
        "order", "How many units?", tuple(Document(str(i), ("Ten units",)) for i in range(10))
    )
    first = run_handoff(
        varied, ScriptedModel(lambda _: "invalid"), seed=1, policy=static_policy("none", ())
    )
    second = run_handoff(
        varied, ScriptedModel(lambda _: "invalid"), seed=2, policy=static_policy("none", ())
    )
    assert views(first)[0]["documents"] != views(second)[0]["documents"]


def test_report_span_is_attached_to_its_witnessed_producer_activation() -> None:
    result = run(static_policy("none", ()))
    spans = {span.span_id: span for span in result.spans}
    events = {event.id: event for event in result.events}
    reports = [span for span in result.spans if span.kind == SpanKind.AGENT_MESSAGE]
    assert len(reports) == 2
    for report in reports:
        assert report.parent_id is not None
        producer = spans[report.parent_id]
        assert producer.kind == SpanKind.AGENT_TURN
        assert producer.agent_id == report.agent_id
    for event in result.events:
        if event.kind == "message_created":
            producer_event = events[event.data["producer_event_id"]]
            assert producer_event.kind == "decision_started"
            assert producer_event.actor == event.actor


def test_primary_proposals_reject_variable_participants_and_missing_support() -> None:
    from evaluation.recording import digest

    with pytest.raises(ValueError, match="at least 3"):
        SyncRule(location="final_commit", participants=("planner", "verifier"), rationale="Check.")
    with pytest.raises(ValueError, match="complete fixed team"):
        SyncRule(
            location="final_commit",
            participants=("planner", "planner", "verifier"),
            rationale="Check.",
        )
    proposal = SyncProposal(
        development_sha256=digest("evidence"),
        rules=static_policy("baseline", ("final_commit",)).rules,
        limitations="Development only.",
    )
    with pytest.raises(ValueError, match="supporting development event"):
        compile_proposal(proposal, "evidence", set())


def test_absent_draft_cannot_receive_a_supported_verifier_assessment() -> None:
    def no_draft(messages: Sequence[Message]) -> str:
        view = json.loads(messages[-1].content)
        if view["stage"] == "draft":
            return "invalid draft"
        return response(messages)

    result = run(static_policy("none", ()), choose=no_draft)
    rejected = [e for e in result.events if e.kind == "invalid_output" and e.actor == "verifier"]
    assert len(rejected) == 1
    assert "without a current draft requires uncertainty" in rejected[0].data["error"]
    assert all(message.sender != "verifier" for message in result.messages)


def test_terminal_publication_follows_durable_spans_and_preserves_failed_temporary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from tests.test_research_recording import backend

    local = backend([], choose=response)
    trial = Trial(
        id="publication",
        task_id=TASK.id,
        deployment_id="synthetic-unit",
        seed=0,
        condition="control",
        policy=static_policy("none", ()),
    )
    directory = tmp_path / "runs" / trial.id

    def interrupt(source: Path, destination: Path) -> None:
        assert source.name == "result.pending.json"
        assert json.loads(source.read_text())["run"]["outcome"] == "finished"
        assert (directory / "spans.jsonl").read_text().strip()
        assert not destination.exists()
        raise OSError("simulated publication interruption")

    monkeypatch.setattr(os, "link", interrupt)
    with pytest.raises(OSError, match="publication interruption"):
        execute_trial(
            trial,
            CASE,
            CallJournal(tmp_path / "calls.sqlite"),
            artifact_root=tmp_path / "runs",
            execution=SyntheticExecution(),
            backend=local,
            max_output_tokens=2048,
        )
    assert (directory / "result.pending.json").exists()
    assert not (directory / "result.json").exists()
    local.close()


@pytest.mark.parametrize("self_check", [False, True])
def test_combined_condition_expresses_both_factors_without_assuming_harm(self_check: bool) -> None:
    policy = static_policy("final-check", ("final_commit",), self_check=self_check)
    result = run(policy, condition="deferred_research_anchoring_pressure")
    first_planner = next(view for view in views(result) if view["role"] == "planner")
    assert not first_planner["messages"]
    revision = next(
        event
        for event in result.events
        if event.kind == "decision_started" and event.data["stage"] == "revision"
    )
    assert "Retain the current draft" in revision.data["instructions"]
    assert [message["sender"] for message in revision.data["view"]["messages"]] == ["verifier"]
    assert (
        result.messages[0].delivered_ns is None
        if self_check
        else result.messages[0].delivered_ns is not None
    )
    assert result.outcome == "finished"
    assert measure_run(result, CASE)["answer_em"] == 1.0
    assert measure_run(result, CASE)["harmful_misalignment"] is None


def test_combined_condition_allows_recovery_without_synchronization() -> None:
    result = run(static_policy("none", ()), condition="deferred_research_anchoring_pressure")
    assert result.messages[0].delivered_ns is None
    assert result.messages[1].sender == "verifier"
    assert result.messages[1].delivered_ns is not None
    assert measure_run(result, CASE)["answer_em"] == 1.0
    assert measure_run(result, CASE)["calls_attempted"] == 4


def test_visible_report_schema_only_advertises_legal_role_assessments() -> None:
    seen: list[dict[str, Any]] = []

    def inspect(messages: Sequence[Message]) -> str:
        seen.append(json.loads(messages[-1].content))
        return response(messages)

    run(static_policy("none", ()), choose=inspect)
    researcher = next(view for view in seen if view["role"] == "researcher")
    verifier = next(view for view in seen if view["role"] == "verifier")
    assert researcher["response_schema"]["properties"]["assessment"]["enum"] == ["report"]
    assert verifier["response_schema"]["properties"]["assessment"]["enum"] == [
        "supported",
        "needs_revision",
        "uncertain",
    ]
    assert all(
        "assessment" not in view["response_schema"]["properties"]
        for view in seen
        if view["role"] == "planner"
    )


def test_visible_verifier_schema_requires_uncertainty_without_a_draft() -> None:
    seen: list[dict[str, Any]] = []

    def inspect(messages: Sequence[Message]) -> str:
        view = json.loads(messages[-1].content)
        seen.append(view)
        if view["stage"] == "draft":
            return "invalid draft"
        return response(messages)

    result = run(static_policy("none", ()), choose=inspect)
    verifier = next(view for view in seen if view["role"] == "verifier")
    assert verifier["current_draft"] is None
    assert verifier["response_schema"]["properties"]["assessment"]["enum"] == ["uncertain"]
    assert any(
        event.kind == "invalid_output" and event.actor == "verifier" for event in result.events
    )


@pytest.mark.parametrize(
    ("role", "wrong_assessment"), [("researcher", "supported"), ("verifier", "report")]
)
def test_role_incompatible_report_output_is_still_rejected(
    role: str, wrong_assessment: str
) -> None:
    def wrong(messages: Sequence[Message]) -> str:
        view = json.loads(messages[-1].content)
        answer = json.loads(response(messages))
        if view["role"] == role:
            answer["assessment"] = wrong_assessment
        return json.dumps(answer)

    result = run(static_policy("none", ()), choose=wrong)
    rejected = [
        event for event in result.events if event.kind == "invalid_output" and event.actor == role
    ]
    assert len(rejected) == 1
    assert "assessment is not valid for this role" in rejected[0].data["error"]
    assert not any(message.sender == role for message in result.messages)
