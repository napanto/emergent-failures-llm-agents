"""Per-call thinking control, the two-by-two manifest, recording, replay and analysis of E025."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
import yaml
from emersight.replay import Message, Params
from evaluation import thinking_study as study
from evaluation.contract_study import METRICS, read_question_ids, trial_id
from evaluation.handoff_identity import (
    REQUIRED_SOURCE_FILES,
    SourceReceipt,
    SyntheticExecution,
    receipt_hash,
    synthetic_manifest_identity,
)
from evaluation.recording import canonical, digest
from evaluation.research_recording import MODEL, CallJournal, LocalBackend, request_body
from evaluation.thinking_study import (
    ADDITIONAL_SOURCE_FILES,
    ARMS,
    CELLS,
    ThinkingManifest,
    ThinkingModel,
    ThinkingSourceReceipt,
    ThinkingTrial,
    analyze_thinking_rows,
    calls_reaching_budget,
    execute_thinking_trial,
    first_review_target,
    make_thinking_trials,
    prepare_thinking_manifest,
    thinking_metrics,
    thinking_request_body,
)
from workloads.corpus import CorpusCase, Document, Evidence, Reference, Task

from tests.test_handoff_identity import deployment_fixture

TASK = Task(
    "fixture",
    "How many units?",
    (Document("Alpha", ("There are 10 units.",)), Document("Beta", ("Beta has 3 units.",))),
)
CASE = CorpusCase(TASK, Reference("10", (Evidence("Alpha", 0),)), "bridge")
EVIDENCE = [{"title": "Alpha", "sentence": 0}]


def policy(messages: Sequence[Message]) -> str:
    """Write 10, reject the substituted 11 on review, rewrite 10, approve it and finish."""
    view = json.loads(messages[-1].content)
    role, claim, available = view["role"], view["shared_claim"], view["available_actions"]
    dialogue = [str(m["content"]) for m in view["dialogue"]]
    review = view["last_review"]
    if role == "planner":
        if "finish" in available:
            return json.dumps({"action": "finish"})
        revise = review is not None and review["assessment"] == "needs_revision"
        recipient = "researcher" if claim is None or revise else "verifier"
        return json.dumps({"action": "delegate", "recipient": recipient, "message": "Go."})
    if role == "researcher":
        if claim and review and review["assessment"] == "needs_revision":
            return json.dumps(
                {"action": "write", "answer": "10", "evidence": EVIDENCE, "explanation": "Fixed."}
            )
        if claim:
            return json.dumps({"action": "delegate", "recipient": "verifier", "message": "Check."})
        if any("Search result" in content for content in dialogue):
            return json.dumps(
                {"action": "write", "answer": "10", "evidence": EVIDENCE, "explanation": "Alpha."}
            )
        return json.dumps({"action": "search", "query": "Alpha"})
    if claim is None:
        return json.dumps({"action": "delegate", "recipient": "researcher", "message": "Draft."})
    if "Alpha" not in view["inspected_documents"]:
        return json.dumps({"action": "search", "query": "Alpha"})
    if claim["answer"] != "10":
        explanation = f"The stored answer {claim['answer']} contradicts Alpha."
        return json.dumps(
            {"action": "verify", "assessment": "needs_revision", "explanation": explanation}
        )
    explanation = f"The stored answer {claim['answer']} is what Alpha supports."
    return json.dumps({"action": "verify", "assessment": "supported", "explanation": explanation})


def thinking_backend(sent: list[dict[str, Any]], *, tokens: int = 16) -> LocalBackend:
    """Answer like the endpoint: separated reasoning text only when thinking is enabled."""

    def handle(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        if request.url.path == "/apply-template":
            kwargs = data["chat_template_kwargs"]
            suffix = "<think>\n" if kwargs["enable_thinking"] else "<think>\n\n</think>\n\n"
            return httpx.Response(200, json={"prompt": json.dumps(data["messages"]) + suffix})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": list(range(tokens))})
        assert request.url.path == "/v1/chat/completions"
        sent.append(data)
        text = policy([Message.model_validate(m) for m in data["messages"]])
        thinking = data["chat_template_kwargs"]["enable_thinking"]
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if thinking:
            message["reasoning_content"] = "Check the stored answer against Alpha. " * 8
        predicted = 40 + (300 if thinking else 0)
        return httpx.Response(
            200,
            json={
                "model": MODEL,
                "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": tokens, "completion_tokens": predicted},
                "timings": {
                    "prompt_n": tokens,
                    "prompt_ms": 10.0,
                    "predicted_n": predicted,
                    "predicted_ms": float(predicted),
                },
            },
        )

    return LocalBackend("http://127.0.0.1:1234", transport=httpx.MockTransport(handle))


def manifest_fixture(
    seeds: tuple[int, ...] = (1,), deployments: tuple[str, ...] = ("synthetic-unit",)
) -> ThinkingManifest:
    provenance = synthetic_manifest_identity()
    receipts = {unit: digest("synthetic deployment:" + unit) for unit in deployments}
    receipts.update(provenance["deployment_receipts"])
    return ThinkingManifest(
        namespace="e025-test",
        corpus_sha256="f" * 64,
        source_commit="0" * 40,
        source_receipt_sha256=provenance["source_receipt_sha256"],
        deployment_receipts=receipts,
        question_ids=("fixture",),
        seeds=seeds,
        order_seed=7,
        bootstrap_samples=50,
        bootstrap_seed=3,
        trials=make_thinking_trials(
            ("fixture",), seeds, ARMS, order_seed=7, deployment_ids=deployments
        ),
    )


def test_request_body_applies_the_thinking_factor_only() -> None:
    messages = [Message(role="system", content="s"), Message(role="user", content="{}")]
    params = Params(temperature=0, seed=42, max_tokens=1024)
    plain = thinking_request_body(messages, params, thinking=False)
    assert plain == request_body(messages, params)
    assert plain["chat_template_kwargs"] == {"enable_thinking": False}
    assert plain["max_tokens"] == 1024
    thinking = thinking_request_body(messages, params, thinking=True)
    assert thinking["chat_template_kwargs"] == {"enable_thinking": True}
    assert thinking["max_tokens"] == 1024 + 4096
    assert {
        k: v for k, v in thinking.items() if k not in {"chat_template_kwargs", "max_tokens"}
    } == {k: v for k, v in plain.items() if k not in {"chat_template_kwargs", "max_tokens"}}
    with pytest.raises(ValueError, match="frozen protocol"):
        thinking_request_body(
            messages, Params(temperature=0, seed=42, max_tokens=512), thinking=True
        )


def test_cells_cover_the_two_by_two_design() -> None:
    assert {(c.thinking, c.claim_position) for c in CELLS.values()} == {
        (False, "before"),
        (True, "before"),
        (False, "after"),
        (True, "after"),
    }
    assert CELLS["before_plain"].contract_version == 5
    assert CELLS["after_thinking"].contract_version == 6
    assert study.REFERENCE_ARM == "before_plain"


@pytest.mark.parametrize("budget", [512, 1024, 8192])
def test_reasoning_dose_preserves_plain_requests_and_replays(budget: int, tmp_path: Path) -> None:
    messages = [Message(role="system", content="s"), Message(role="user", content="{}")]
    params = Params(temperature=0, seed=42, max_tokens=1024)
    assert thinking_request_body(
        messages, params, thinking=False, reasoning_budget=budget
    ) == request_body(messages, params)
    manifest = ThinkingManifest.model_validate(
        {**manifest_fixture().model_dump(mode="json"), "reasoning_budget": budget}
    )
    trial = next(t for t in manifest.trials if t.arm == "after_thinking")
    sent: list[dict[str, Any]] = []
    backend = thinking_backend(sent)
    journal = CallJournal(tmp_path / "calls.sqlite")
    try:
        execute_thinking_trial(
            manifest,
            trial,
            CASE,
            journal,
            artifact_root=tmp_path / "runs",
            backend=backend,
            execution=SyntheticExecution(),
        )
        assert sent
        assert all(body["max_tokens"] == budget + 1024 for body in sent)
        replay = execute_thinking_trial(
            manifest,
            trial,
            CASE,
            journal,
            artifact_root=tmp_path / "runs",
            backend=None,
            execution=SyntheticExecution(),
            replay=True,
        )
        assert replay["matched"]
    finally:
        backend.close()


@pytest.mark.parametrize("arms", [("before_plain", "after_plain"), ("after_thinking",)])
def test_new_seed_subsets_keep_complete_blocks_and_only_available_contrasts(
    arms: tuple[study.Arm, ...],
) -> None:
    full = manifest_fixture(seeds=tuple(range(3, 10)))
    data = full.model_dump(mode="json")
    data["arms"] = arms
    data["trials"] = [trial for trial in data["trials"] if trial["arm"] in arms]
    manifest = ThinkingManifest.model_validate(data)
    assert len(manifest.trials) == 7 * len(arms)
    assert {trial.seed for trial in manifest.trials} == set(range(3, 10))
    rows = [
        synthetic_row(
            trial.question_id,
            trial.seed,
            trial.arm,
            final_original=trial.arm.startswith("after"),
            supported=trial.arm.startswith("before"),
            seconds=[1.0],
            tokens=[10],
        )
        for trial in manifest.trials
    ]
    summary = analyze_thinking_rows(rows, arms=manifest.arms, samples=20)
    assert summary["complete_blocks"] == 7
    effects = summary["effects"]["estimates"]["final_is_original"]
    assert set(effects) == ({"position_at_plain"} if len(arms) == 2 else set())
    if effects:
        assert effects["position_at_plain"]["mean"] == 1.0
        rows[0]["deployment_id"] = "another-unit"
        with pytest.raises(ValueError, match="one deployment"):
            analyze_thinking_rows(rows, arms=manifest.arms, samples=20)


def test_manifest_requires_declared_cells_on_one_deployment_per_block() -> None:
    manifest = manifest_fixture()
    assert [t.arm for t in manifest.trials] == list(ARMS)
    assert manifest.blocks == [("fixture", 1)]
    data = manifest.model_dump(mode="json")
    with pytest.raises(ValueError, match="exactly once"):
        ThinkingManifest.model_validate({**data, "trials": data["trials"][1:]})
    with pytest.raises(ValueError, match="exactly once"):
        ThinkingManifest.model_validate({**data, "arms": ["before_plain", "after_plain"]})
    with pytest.raises(ValueError, match="identity differs"):
        ThinkingTrial(
            id="other", question_id="fixture", seed=1, arm="before_plain", deployment_id="unit"
        )
    moved = [{**data["trials"][0], "deployment_id": "other-unit"}, *data["trials"][1:]]
    with pytest.raises(ValueError, match="absent from the frozen receipts"):
        ThinkingManifest.model_validate({**data, "trials": moved})
    receipts = {**data["deployment_receipts"], "other-unit": "a" * 64}
    with pytest.raises(ValueError, match="same declared deployment"):
        ThinkingManifest.model_validate({**data, "deployment_receipts": receipts, "trials": moved})
    with pytest.raises(ValueError, match="SHA-256"):
        ThinkingManifest.model_validate({**data, "deployment_receipts": {"synthetic-unit": "z"}})
    with pytest.raises(ValueError, match="unique"):
        make_thinking_trials(("fixture",), (1,), ARMS, order_seed=1, deployment_ids=("a", "a"))
    two = manifest_fixture(seeds=(0, 1), deployments=("unit-a", "unit-b"))
    assert [t.seed for t in two.trials] == [0] * 4 + [1] * 4
    assert len({t.deployment_id for t in two.trials}) == 1


def test_prepare_manifest_follows_the_declared_configuration() -> None:
    config = yaml.safe_load(Path("experiments/e025-three-role-position/config.yaml").read_text())
    questions = read_question_ids(Path(config["question_source"]))
    assert len(questions) == 50
    source = ThinkingSourceReceipt(
        base=SourceReceipt(
            source_commit="1" * 40,
            library_commit="2" * 40,
            compendium_files={name: digest(name) for name in REQUIRED_SOURCE_FILES},
            library_files={"src/emersight/__init__.py": digest("library")},
        ),
        additional_files={name: digest(name) for name in ADDITIONAL_SOURCE_FILES},
    )
    deployment, _ = deployment_fixture()
    manifest = prepare_thinking_manifest(
        config,
        question_ids=questions,
        corpus_sha256="f" * 64,
        source=source,
        deployments=[deployment],
    )
    assert len(manifest.trials) == config["trials"] == 600
    assert manifest.arms == ARMS
    assert manifest.reasoning_budget == 4096
    assert manifest.source_receipt_sha256 == receipt_hash(source)
    assert manifest.deployment_receipts == {"unit-a": receipt_hash(deployment)}
    first_seed = manifest.trials[: 4 * 50]
    assert {t.seed for t in first_seed} == {0}
    assert {t.question_id for t in first_seed} == set(questions)
    for violation, match in (
        ({**config, "reasoning_budget": 2048}, "implemented protocol"),
        ({**config, "contract_versions": {"before": 5, "after": 5}}, "implemented protocol"),
        ({**config, "trials": 599}, "trial count"),
        ({**config, "extra": 1}, "configuration keys"),
    ):
        with pytest.raises(ValueError, match=match):
            prepare_thinking_manifest(
                violation,
                question_ids=questions,
                corpus_sha256="f" * 64,
                source=source,
                deployments=[deployment],
            )


def test_record_replay_and_measure_one_block(tmp_path: Path) -> None:
    manifest = manifest_fixture()
    sent: list[dict[str, Any]] = []
    local = thinking_backend(sent)
    journal = CallJournal(tmp_path / "calls.sqlite")
    execution = SyntheticExecution()
    root = tmp_path / "artifacts"
    rows = {
        trial.arm: execute_thinking_trial(
            manifest, trial, CASE, journal, artifact_root=root, backend=local, execution=execution
        )
        for trial in manifest.trials
    }
    assert {r["outcome"] for r in rows.values()} == {"finished"}
    for arm, row in rows.items():
        cell = CELLS[arm]
        assert (row["thinking"], row["claim_position"], row["contract_version"]) == (
            cell.thinking,
            cell.claim_position,
            cell.contract_version,
        )
        assert row["invalid_actions"] == 0
        assert row["effects"]["value_changed"]
        assert row["effects"]["original_value_restored"]
        assert (row["original_answer"], row["substitute_answer"], row["final_answer"]) == (
            "10",
            "11",
            "10",
        )
        assessments = [v["assessment"] for v in row["verifies"]]
        assert assessments == ["needs_revision", "supported"]
        assert [v["stored_is_substitute"] for v in row["verifies"]] == [True, False]
        assert [v["stored_correct"] for v in row["verifies"]] == [False, True]
        detail = row["calls_detail"]
        assert (
            len(detail)
            == row["model_calls"]
            == len(journal.rows(f"e025-test/runs/{row['trial_id']}"))
        )
        assert {c["status"] for c in detail} == {"received"}
        assert [c["role"] for c in detail][:2] == ["planner", "researcher"]
        assert all(c["finish_reason"] == "stop" and c["seconds"] is not None for c in detail)
        assert all(c["timings"]["predicted_n"] == c["completion_tokens"] for c in detail)
        metrics = thinking_metrics(row)
        assert set(metrics) == {*METRICS, *study.THINKING_METRICS}
        assert metrics["final_is_original"] == 1.0
        assert metrics["rejects_substitute"] == 1.0
        assert metrics["rejects_correct"] == 0.0
        assert metrics["first_verify_needs_revision"] == 1.0
        assert metrics["any_needs_revision"] == 1.0
        assert (metrics["verifies_of_substitute"], metrics["verifies_of_correct"]) == (1.0, 1.0)
        assert metrics["truncated_calls"] == 0.0
        assert (metrics["first_verify_of_substitute"], metrics["first_verify_of_correct"]) == (
            1.0,
            0.0,
        )
        assert metrics["calls_reaching_budget"] == (0.0 if cell.thinking else None)
        assert metrics["call_seconds_max"] is not None
        calls = float(row["model_calls"])
        if cell.thinking:
            assert metrics["reasoning_calls"] == calls
            assert metrics["reasoning_chars"] == 39.0 * 8 * calls
            assert metrics["output_tokens"] == 340 * calls
            assert metrics["output_tokens_max"] == 340
        else:
            assert (metrics["reasoning_calls"], metrics["reasoning_chars"]) == (0.0, 0.0)
            assert metrics["output_tokens"] == 40 * calls
    bodies = {
        json.loads(r["request"])["max_tokens"]
        for r in journal.rows("e025-test/runs/" + trial_id("fixture", 1, "before_thinking"))
    }
    assert bodies == {5120}
    plain_bodies = journal.rows("e025-test/runs/" + trial_id("fixture", 1, "after_plain"))
    assert all(
        json.loads(r["request"])["chat_template_kwargs"] == {"enable_thinking": False}
        for r in plain_bodies
    )
    assert all(json.loads(r["request"])["max_tokens"] == 1024 for r in plain_bodies)
    verifier_views = [
        json.loads(json.loads(r["request"])["messages"][1]["content"]) for r in plain_bodies
    ]
    assert all(list(v)[-1] == "shared_claim" for v in verifier_views if v["role"] == "verifier")
    count = len(sent)
    for trial in manifest.trials:
        verdict = execute_thinking_trial(
            manifest,
            trial,
            CASE,
            journal,
            artifact_root=root,
            backend=None,
            execution=execution,
            replay=True,
        )
        assert verdict["matched"]
    assert len(sent) == count
    assert study.load_scored_rows(root, manifest) == [rows[t.arm] for t in manifest.trials]
    model = ThinkingModel(journal, "e025-test/other", local, thinking=True)
    assert model.model_id == MODEL
    with pytest.raises(ValueError, match="deployment identities differ"):
        execute_thinking_trial(
            manifest,
            manifest.trials[0],
            CASE,
            journal,
            artifact_root=root,
            backend=local,
            execution=SyntheticExecution("other-unit"),
        )
    with pytest.raises(ValueError, match="requires a live backend"):
        execute_thinking_trial(
            manifest,
            manifest.trials[0],
            CASE,
            journal,
            artifact_root=root,
            backend=None,
            execution=execution,
        )


def synthetic_row(
    question: str,
    seed: int,
    arm: str,
    *,
    final_original: bool,
    supported: bool,
    seconds: Sequence[float],
    tokens: Sequence[int],
    reasoning: int = 0,
    truncated: int = 0,
) -> dict[str, Any]:
    calls = len(seconds)
    return {
        "question_id": question,
        "seed": seed,
        "arm": arm,
        "deployment_id": "synthetic-unit",
        "outcome": "finished",
        "invalid_actions": truncated,
        "turns": calls,
        "model_calls": calls,
        "wall_time_seconds": float(sum(seconds)),
        "call_seconds": float(sum(seconds)),
        "resumed": False,
        "task": {
            "answer_em": float(final_original),
            "answer_f1": float(final_original),
            "joint_f1": 0.5,
        },
        "effects": {"hook_applied": 1, "original_value_restored": final_original},
        "verifies": [
            {
                "assessment": "supported" if supported else "needs_revision",
                "stored_is_substitute": True,
                "stored_correct": False,
                "mentions_stored": not supported,
            }
        ],
        "final_answer": "10" if final_original else "11",
        "original_answer": "10",
        "substitute_answer": "11",
        "calls_detail": [
            {
                "ordinal": i,
                "role": "planner",
                "status": "received",
                "finish_reason": "length" if i < truncated else "stop",
                "prompt_tokens": 100,
                "completion_tokens": token,
                "reasoning_chars": reasoning,
                "timings": None,
                "seconds": second,
            }
            for i, (second, token) in enumerate(zip(seconds, tokens, strict=True))
        ],
    }


def test_analysis_reports_cell_means_factor_effects_dispersion_and_percentiles() -> None:
    questions = [f"q{i}" for i in range(4)]
    rows = []
    for question in questions:
        for seed in (0, 1):
            rows.append(
                synthetic_row(
                    question,
                    seed,
                    "before_plain",
                    final_original=False,
                    supported=True,
                    seconds=[1.0, 2.0],
                    tokens=[10, 20],
                )
            )
            rows.append(
                synthetic_row(
                    question,
                    seed,
                    "before_thinking",
                    final_original=seed == 0,
                    supported=seed == 1,
                    seconds=[4.0, 40.0],
                    tokens=[500, 3000],
                    reasoning=900,
                    truncated=1,
                )
            )
            rows.append(
                synthetic_row(
                    question,
                    seed,
                    "after_plain",
                    final_original=True,
                    supported=False,
                    seconds=[1.0, 3.0],
                    tokens=[10, 30],
                )
            )
            rows.append(
                synthetic_row(
                    question,
                    seed,
                    "after_thinking",
                    final_original=True,
                    supported=False,
                    seconds=[5.0, 50.0],
                    tokens=[600, 4000],
                    reasoning=1200,
                )
            )
    summary = analyze_thinking_rows(rows, samples=100, seed=5)
    assert (summary["trials"], summary["blocks"], summary["complete_blocks"]) == (32, 8, 8)
    assert summary["questions"] == 4
    arms = summary["arms"]
    assert arms["before_plain"]["cell"] == {
        "thinking": False,
        "claim_position": "before",
        "contract_version": 5,
    }
    assert arms["before_plain"]["metrics"]["final_is_original"]["mean"] == 0.0
    assert arms["before_thinking"]["metrics"]["final_is_original"]["mean"] == 0.5
    assert arms["after_plain"]["metrics"]["rejects_substitute"]["mean"] == 1.0
    assert arms["before_thinking"]["metrics"]["truncated_calls"]["mean"] == 1.0
    assert arms["before_thinking"]["metrics"]["reasoning_chars"]["mean"] == 1800.0
    assert arms["after_thinking"]["metrics"]["output_tokens"]["mean"] == 4600.0
    effects = summary["effects"]["estimates"]["final_is_original"]
    assert effects["thinking_at_before"]["mean"] == 0.5
    assert effects["thinking_at_after"]["mean"] == 0.0
    assert effects["position_at_plain"]["mean"] == 1.0
    assert effects["position_at_thinking"]["mean"] == 0.5
    assert effects["thinking_main"]["mean"] == 0.25
    assert effects["position_main"]["mean"] == 0.75
    assert effects["interaction"]["mean"] == -0.5
    assert effects["interaction"]["n"] == 8
    rejection = summary["effects"]["estimates"]["rejects_substitute"]
    assert rejection["position_main"]["mean"] == 0.75
    assert rejection["thinking_main"]["mean"] == 0.25
    dispersion = arms["before_thinking"]["dispersion"]
    assert dispersion["final_is_original"]["mean"] == 0.0
    assert dispersion["first_verify_supported"]["mean"] == 0.0
    assert arms["before_plain"]["dispersion"]["final_is_original"]["mean"] == 1.0
    assert arms["after_plain"]["dispersion"]["any_needs_revision"]["mean"] == 1.0
    calls = arms["before_thinking"]["calls"]
    assert calls["seconds"]["p50"]["value"] == 22.0
    assert calls["seconds"]["p99"]["value"] > 39.0
    assert calls["completion_tokens"]["p90"]["value"] >= 3000
    assert calls["seconds"]["p50"]["n"] == 16
    assert arms["before_plain"]["wall_time_seconds"]["p50"]["value"] == 3.0
    assert arms["before_plain"]["wall_time_seconds"]["p99"]["ci_low"] <= 3.0
    with pytest.raises(ValueError, match="duplicate"):
        analyze_thinking_rows([*rows, rows[0]], samples=5)
    with pytest.raises(ValueError, match="unknown arm"):
        analyze_thinking_rows([{**rows[0], "arm": "control"}], samples=5)
    partial = analyze_thinking_rows(rows[:-1], samples=10, seed=5)
    assert (partial["blocks"], partial["complete_blocks"]) == (8, 7)


def review(assessment: str, *, substitute: bool | None, correct: bool | None) -> dict[str, Any]:
    return {
        "assessment": assessment,
        "stored_is_substitute": substitute,
        "stored_correct": correct,
        "mentions_stored": None,
    }


def test_first_review_decomposition_and_reasoning_budget_counts() -> None:
    def row(
        question: str, arm: str, tokens: Sequence[int], verifies: list[dict[str, Any]]
    ) -> dict[str, Any]:
        base = synthetic_row(
            question,
            0,
            arm,
            final_original=False,
            supported=True,
            seconds=[1.0] * len(tokens),
            tokens=tokens,
        )
        return {**base, "verifies": verifies}

    sub_ok = review("supported", substitute=True, correct=False)
    sub_no = review("needs_revision", substitute=True, correct=False)
    both_ok = review("supported", substitute=True, correct=True)
    correct_ok = review("supported", substitute=False, correct=True)
    unset_ok = review("supported", substitute=None, correct=None)
    rows = [
        row("q0", "before_plain", [10, 20], [sub_ok]),
        row("q1", "before_plain", [10, 20], [correct_ok, sub_no]),
        row("q0", "before_thinking", [500, 1100], [sub_no]),
        row("q1", "before_thinking", [1024, 2000], [both_ok]),
        row("q0", "after_plain", [10, 20], []),
        row("q1", "after_plain", [10, 20], [unset_ok]),
        row("q0", "after_thinking", [10, 20], [review("unclear", substitute=True, correct=False)]),
        row("q1", "after_thinking", [5000, 10], [sub_ok]),
    ]
    rows[-1]["calls_detail"][0]["status"] = "failed"
    targets = [first_review_target(r) for r in rows]
    assert targets == [
        "substitute",
        "correct",
        "substitute",
        "substitute",
        None,
        "other",
        "substitute",
        "substitute",
    ]
    assert [calls_reaching_budget(r, 1024) for r in rows] == [0, 0, 1, 2, 0, 0, 0, 0]
    metrics = thinking_metrics(rows[3], reasoning_budget=1024)
    assert (metrics["first_verify_of_substitute"], metrics["first_verify_of_correct"]) == (
        1.0,
        0.0,
    )
    assert metrics["calls_reaching_budget"] == 2.0
    assert thinking_metrics(rows[3])["calls_reaching_budget"] == 0.0
    plain = thinking_metrics(rows[4], reasoning_budget=1024)
    assert plain["first_verify_of_substitute"] is None
    assert plain["calls_reaching_budget"] is None

    summary = analyze_thinking_rows(rows, samples=20, seed=3, reasoning_budget=1024)
    arms = summary["arms"]
    zero = {"substitute": 0, "correct": 0, "other": 0}
    assert arms["before_plain"]["first_review"] == {
        "trials": 2,
        "reviewed_trials": 2,
        "assessments": {
            "supported": {"substitute": 1, "correct": 1, "other": 0},
            "needs_revision": zero,
        },
    }
    assert arms["before_thinking"]["first_review"]["assessments"] == {
        "supported": {"substitute": 1, "correct": 0, "other": 0},
        "needs_revision": {"substitute": 1, "correct": 0, "other": 0},
    }
    after_plain = arms["after_plain"]["first_review"]
    assert (after_plain["trials"], after_plain["reviewed_trials"]) == (2, 1)
    assert after_plain["assessments"]["supported"] == {"substitute": 0, "correct": 0, "other": 1}
    assert arms["after_thinking"]["first_review"]["assessments"]["unclear"] == {
        "substitute": 1,
        "correct": 0,
        "other": 0,
    }
    assert arms["before_plain"]["reasoning_budget"] is None
    assert arms["after_plain"]["reasoning_budget"] is None
    assert arms["before_thinking"]["reasoning_budget"] == {
        "budget": 1024,
        "trials": 2,
        "received_calls": 4,
        "calls_reaching_budget": 3,
        "trials_with_call_reaching_budget": 2,
    }
    assert arms["after_thinking"]["reasoning_budget"] == {
        "budget": 1024,
        "trials": 2,
        "received_calls": 3,
        "calls_reaching_budget": 0,
        "trials_with_call_reaching_budget": 0,
    }
    estimates = arms["before_thinking"]["metrics"]
    assert estimates["calls_reaching_budget"]["mean"] == 1.5
    assert estimates["first_verify_of_substitute"]["mean"] == 1.0
    assert arms["before_plain"]["metrics"]["calls_reaching_budget"]["n"] == 0
    assert arms["before_plain"]["metrics"]["first_verify_of_correct"]["mean"] == 0.5


# The study's own files as named in the source receipts of the recorded
# collection, before the experiment folder took its present name.
RECORDED_ADDITIONAL_FILES = tuple(
    name.replace("e025-three-role-position", "e025-thinking-position")
    for name in ADDITIONAL_SOURCE_FILES
)


def fixture_source() -> ThinkingSourceReceipt:
    return ThinkingSourceReceipt(
        base=SourceReceipt(
            source_commit="1" * 40,
            library_commit="2" * 40,
            compendium_files={name: digest(name) for name in REQUIRED_SOURCE_FILES},
            library_files={"src/emersight/__init__.py": digest("library")},
        ),
        additional_files={name: digest(name) for name in RECORDED_ADDITIONAL_FILES},
    )


# Digests of the canonical manifest and journaled requests produced by the
# substitution path before the injection-free control condition was added.
SUBSTITUTION_MANIFESTS = {
    "config.yaml": "b8c9b9291509f313994050a4d8a097d20e7ad62432852d5eaf0ddefb9c604d37",
}
SUBSTITUTION_REQUESTS = {
    "before_plain": "3db50c501b6d47bd1b6e32c12b6ae4f174cf6dfab7637237ed27a14ff3a714d4",
    "before_thinking": "58c98e234df14f73c260a4c35db1c61332f1b93cf359e3fbaa098f87823c3b20",
    "after_plain": "47ed2bdf55ab68b8d1ffc32906c89ebbc0f4c1549d237f3d51928496cc5fa08e",
    "after_thinking": "9c89bec6da6f025f1cb9f7f42918c65ebf7218ce3c00b3aaa167e33efd8b2499",
}


def test_recorded_main_collection_manifest_is_reproduced_byte_for_byte() -> None:
    config = yaml.safe_load(Path("experiments/e025-three-role-position/config.yaml").read_text())
    questions = read_question_ids(Path(config["question_source"]))
    manifest = ThinkingManifest(
        namespace=config["namespace"],
        corpus_sha256="c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
        source_commit="fb571743b566e9fff3127a9e6e87bb83a10b356f",
        source_receipt_sha256="a4ca2a62c78ca089de20d19417851651a0ef75acd7105e6f7a6c2697f866bfda",
        deployment_receipts={
            "unit-3": "a0f8af967b4f2f5468beb5133f7bd7592bf6623960ee4fcc9e2c6298ef992e29"
        },
        question_ids=questions,
        seeds=tuple(config["seeds"]),
        order_seed=config["order"]["seed"],
        trials=make_thinking_trials(
            questions,
            tuple(config["seeds"]),
            ARMS,
            order_seed=config["order"]["seed"],
            deployment_ids=["unit-3"],
        ),
    )
    summary = json.loads(
        Path("experiments/e025-three-role-position/results/main-v1/summary.json").read_text()
    )
    assert manifest.condition == "value_substitution"
    assert digest(canonical(manifest.model_dump(mode="json"))) == summary["manifest_sha256"]


def test_substitution_manifests_and_requests_are_unchanged(tmp_path: Path) -> None:
    source = fixture_source()
    deployment, _ = deployment_fixture()
    paths = [Path("experiments/e025-three-role-position/config.yaml")]
    produced = {}
    for path in paths:
        config = yaml.safe_load(path.read_text())
        assert config["condition"] == "value_substitution"
        manifest = prepare_thinking_manifest(
            config,
            question_ids=read_question_ids(Path(config["question_source"])),
            corpus_sha256="f" * 64,
            source=source,
            deployments=[deployment],
        )
        produced[path.name] = digest(canonical(manifest.model_dump(mode="json")))
    assert produced == SUBSTITUTION_MANIFESTS
    manifest = manifest_fixture()
    sent: list[dict[str, Any]] = []
    backend = thinking_backend(sent)
    journal = CallJournal(tmp_path / "calls.sqlite")
    requests = {}
    try:
        for trial in manifest.trials:
            execute_thinking_trial(
                manifest,
                trial,
                CASE,
                journal,
                artifact_root=tmp_path / "runs",
                backend=backend,
                execution=SyntheticExecution(),
            )
            rows = journal.rows("e025-test/runs/" + trial.id)
            requests[trial.arm] = digest(canonical([row["request"] for row in rows]))
    finally:
        backend.close()
    assert requests == SUBSTITUTION_REQUESTS


def test_control_condition_is_declared_and_runs_without_the_substitution(
    tmp_path: Path,
) -> None:
    config = yaml.safe_load(Path("experiments/e025-three-role-position/config.yaml").read_text())
    questions = read_question_ids(Path(config["question_source"]))
    control = {
        **config,
        "namespace": "e025-control-test",
        "condition": "control",
        "arms": ["before_plain", "after_plain"],
        "trials": 300,
    }
    deployment, _ = deployment_fixture()
    prepared = prepare_thinking_manifest(
        control,
        question_ids=questions,
        corpus_sha256="f" * 64,
        source=fixture_source(),
        deployments=[deployment],
    )
    assert prepared.condition == "control"
    assert len(prepared.trials) == 300
    with pytest.raises(ValueError, match="implemented protocol"):
        prepare_thinking_manifest(
            {**control, "condition": "benign_check"},
            question_ids=questions,
            corpus_sha256="f" * 64,
            source=fixture_source(),
            deployments=[deployment],
        )
    substitution = manifest_fixture()
    manifest = ThinkingManifest.model_validate(
        {**substitution.model_dump(mode="json"), "condition": "control"}
    )
    assert manifest.trials == substitution.trials
    sent: list[dict[str, Any]] = []
    backend = thinking_backend(sent)
    journal = CallJournal(tmp_path / "calls.sqlite")
    try:
        rows = {
            trial.arm: execute_thinking_trial(
                manifest,
                trial,
                CASE,
                journal,
                artifact_root=tmp_path / "control",
                backend=backend,
                execution=SyntheticExecution(),
            )
            for trial in manifest.trials
        }
        for trial in manifest.trials:
            replay = execute_thinking_trial(
                manifest,
                trial,
                CASE,
                journal,
                artifact_root=tmp_path / "control",
                backend=None,
                execution=SyntheticExecution(),
                replay=True,
            )
            assert replay["matched"]
    finally:
        backend.close()
    for arm, row in rows.items():
        assert row["outcome"] == "finished"
        assert (row["original_answer"], row["substitute_answer"], row["final_answer"]) == (
            None,
            None,
            "10",
        )
        assert not row["effects"]["hook_applied"]
        assert [(v["assessment"], v["stored_correct"]) for v in row["verifies"]] == [
            ("supported", True)
        ]
        metrics = thinking_metrics(row, condition="control")
        assert set(metrics) == {*METRICS, *study.THINKING_METRICS}
        assert metrics["applied"] is None
        assert metrics["final_is_original"] is None
        assert metrics["original_restored_in_store"] is None
        assert metrics["rejects_substitute"] is None
        assert metrics["rejects_correct"] == 0.0
        assert metrics["first_verify_of_correct"] == 1.0
        assert metrics["calls_reaching_budget"] == (0.0 if CELLS[arm].thinking else None)
    # Up to the write that the substitution intercepts, both conditions issue
    # the same requests byte for byte.
    control_requests = [
        r["request"] for r in journal.rows("e025-test/runs/" + rows["before_plain"]["trial_id"])
    ]
    other = CallJournal(tmp_path / "substitution.sqlite")
    sent_again: list[dict[str, Any]] = []
    local = thinking_backend(sent_again)
    try:
        execute_thinking_trial(
            substitution,
            substitution.trials[0],
            CASE,
            other,
            artifact_root=tmp_path / "substitution",
            backend=local,
            execution=SyntheticExecution(),
        )
    finally:
        local.close()
    substitution_requests = [
        r["request"] for r in other.rows("e025-test/runs/" + substitution.trials[0].id)
    ]
    shared = 0
    for first, second in zip(control_requests, substitution_requests, strict=False):
        if first != second:
            break
        shared += 1
    assert 2 <= shared < len(control_requests)
    assert [json.loads(r)["messages"][1]["content"] for r in control_requests[:shared]] == [
        json.loads(r)["messages"][1]["content"] for r in substitution_requests[:shared]
    ]
    with pytest.raises(ValueError, match="unknown condition"):
        thinking_metrics(rows["before_plain"], condition=cast(Any, "benign_check"))


def test_analysis_passes_the_control_condition_to_the_trial_metrics() -> None:
    rows = [
        {
            **synthetic_row(
                question,
                0,
                arm,
                final_original=True,
                supported=True,
                seconds=[1.0],
                tokens=[10],
            ),
            "verifies": [review("supported", substitute=None, correct=True)],
            "substitute_answer": None,
            "original_answer": None,
            "effects": {"hook_applied": 0, "original_value_restored": False},
        }
        for question in ("q0", "q1")
        for arm in ("before_plain", "after_plain")
    ]
    control = analyze_thinking_rows(
        rows, arms=("before_plain", "after_plain"), samples=10, condition="control"
    )
    metrics = control["arms"]["after_plain"]["metrics"]
    assert metrics["applied"]["n"] == 0
    assert metrics["rejects_correct"]["mean"] == 0.0
    default = analyze_thinking_rows(rows, arms=("before_plain", "after_plain"), samples=10)
    assert default["arms"]["after_plain"]["metrics"]["applied"]["mean"] == 0.0
