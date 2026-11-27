"""Fresh matched handoff trials, immutable call recordings and independent scores."""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from emersight.replay import Completion, Message, Params
from pydantic import BaseModel, ConfigDict, Field, model_validator
from workloads.corpus import CorpusCase
from workloads.handoff import Condition, HandoffEvent, HandoffResult, run_handoff, serialize_result
from workloads.handoff_policy import Policy, seeded_policy

from evaluation.handoff_identity import ExecutionContext, ExecutionIdentity, SyntheticExecution
from evaluation.recording import canonical, digest
from evaluation.research_recording import MODEL, CallJournal, LocalBackend
from evaluation.task_metrics import evaluate_final


class Sampling(BaseModel):
    """Frozen decoding controls for this study, independent of earlier protocols."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_k: int = Field(default=1, ge=0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)


class Trial(BaseModel):
    """One frozen task/seed/policy/condition identity; repeats never alias calls."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    task_id: str
    deployment_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    seed: int = Field(ge=0)
    condition: Condition
    policy: Policy


class Manifest(BaseModel):
    """A complete ordered trial grid frozen before collecting task outcomes."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = 1
    phase: Literal["smoke", "development", "held_out"]
    model: Literal["qwen3.6-35b-a3b-b10920-q4"] = "qwen3.6-35b-a3b-b10920-q4"
    corpus_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    source_receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    deployment_receipts: dict[str, str]
    max_output_tokens: int = Field(default=2048, ge=128, le=8192)
    sampling: Sampling = Field(default_factory=Sampling)
    order_seed: int = Field(ge=0)
    development_task_ids: tuple[str, ...]
    trials: tuple[Trial, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_grid(self) -> Manifest:
        """Reject aliased identities and held-out reuse before network dispatch."""
        if len({t.id for t in self.trials}) != len(self.trials):
            raise ValueError("trial identities must be unique")
        cells: dict[tuple[str, str, str], set[int]] = {}
        identities = set()
        assigned: dict[tuple[str, int, str], str] = {}
        for trial in self.trials:
            if trial.deployment_id not in self.deployment_receipts:
                raise ValueError("trial deployment is absent from the frozen receipts")
            block = (trial.task_id, trial.seed, trial.condition)
            if block in assigned and assigned[block] != trial.deployment_id:
                raise ValueError("paired policy arms must use the same declared deployment")
            assigned[block] = trial.deployment_id
            identity = (trial.task_id, trial.condition, trial.policy.name, trial.seed)
            if identity in identities:
                raise ValueError("duplicate task/condition/policy/seed cell")
            identities.add(identity)
            cells.setdefault(identity[:3], set()).add(trial.seed)
        if self.phase != "smoke" and any(len(seeds) < 10 for seeds in cells.values()):
            raise ValueError("each task/condition/policy cell requires at least ten seeds")
        tasks = {t.task_id for t in self.trials}
        if self.phase != "smoke" and len(tasks) < 5:
            raise ValueError("a study phase requires at least five task groups")
        if self.phase == "development" and tasks - set(self.development_task_ids):
            raise ValueError("development tasks must be declared before collection")
        if self.phase == "held_out" and tasks & set(self.development_task_ids):
            raise ValueError("held-out tasks overlap declared development tasks")
        return self


def make_trials(
    task_ids: Sequence[str],
    seeds: Sequence[int],
    conditions: Sequence[Condition],
    policies: Sequence[Policy],
    *,
    order_seed: int,
    random_budget: int | None = None,
    deployment_ids: Sequence[str] = ("unit-1",),
) -> tuple[Trial, ...]:
    """Randomize paired blocks and arm order while preserving fresh call identities."""
    if not deployment_ids or len(set(deployment_ids)) != len(deployment_ids):
        raise ValueError("deployment IDs must be nonempty and unique")
    rng = random.Random(order_seed)
    blocks = [
        (task, seed, condition) for task in task_ids for seed in seeds for condition in conditions
    ]
    rng.shuffle(blocks)
    trials = []
    for task, seed, condition in blocks:
        unit = deployment_ids[int(digest(canonical([task, seed]))[:16], 16) % len(deployment_ids)]
        arms = list(policies)
        if random_budget is not None:
            arms.append(seeded_policy(seed, random_budget))
        rng.shuffle(arms)
        for policy in arms:
            identity = digest(canonical([task, seed, condition, policy.model_dump(mode="json")]))[
                :20
            ]
            trials.append(
                Trial(
                    id=identity,
                    task_id=task,
                    deployment_id=unit,
                    seed=seed,
                    condition=condition,
                    policy=policy,
                )
            )
    return tuple(trials)


class RecordedHandoffModel:
    """A separate actor protocol with configurable allowance and no prefix reuse."""

    model_id = MODEL

    def __init__(
        self,
        journal: CallJournal,
        run: str,
        backend: LocalBackend | None,
        *,
        sampling: Sampling | None = None,
    ) -> None:
        self.journal = journal
        self.run = run
        self.backend = backend
        self.calls = 0
        self.sampling = sampling or Sampling()

    def complete(self, messages: Sequence[Message], params: Params | None = None) -> Completion:
        """Record each attempt by trial and ordinal, preserving backend failures."""
        actual = params or Params(max_tokens=2048, seed=0)
        if (
            actual.temperature != self.sampling.temperature
            or actual.seed is None
            or not 128 <= actual.max_tokens <= 8192
        ):
            raise ValueError("handoff actor settings differ from the supported protocol")
        body = {
            "model": MODEL,
            "messages": [m.model_dump() for m in messages],
            "temperature": actual.temperature,
            "seed": actual.seed,
            "max_tokens": actual.max_tokens,
            "top_k": self.sampling.top_k,
            "top_p": self.sampling.top_p,
            "cache_prompt": False,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        ordinal = self.calls
        self.calls += 1
        return self.journal.call(self.run, ordinal, body, backend=self.backend, source=None)


def measure_run(result: HandoffResult, case: CorpusCase) -> dict[str, Any]:
    """Score outcomes outside the workload and count operational evidence separately."""
    counts = Counter(e.kind for e in result.events)
    responses = [e for e in result.events if e.kind == "model_response"]
    usage_known = all(e.data["usage"] is not None for e in responses)
    intervention_times = [
        int(e.data["elapsed_ns"]) for e in result.events if e.kind == "intervention_finished"
    ]
    delivered = [r for r in result.messages if r.delivered_ns is not None]
    reads = [e for e in result.events if e.kind == "decision_started" and e.actor == "planner"]
    last_view = reads[-1].data["view"] if reads else {"messages": []}
    final_visible = {m["id"] for m in last_view["messages"]}
    dispositions = result.final["acknowledgments"] if result.final else []
    acknowledged = {ack["message_id"] for ack in dispositions}
    return {
        **evaluate_final(result.final, case.reference),
        "outcome": result.outcome,
        "latency_seconds": result.elapsed_ns / 1e9,
        "calls_attempted": counts["decision_started"],
        "calls_completed": counts["model_response"],
        "invalid_outputs": counts["invalid_output"],
        "call_errors": counts["call_error"],
        "activations": counts["intervention_started"],
        "valid_interventions": sum(
            e.data["valid"] for e in result.events if e.kind == "intervention_finished"
        ),
        "intervention_seconds": sum(intervention_times) / 1e9,
        "messages_created": len(result.messages),
        "messages_delivered": len(delivered),
        "messages_pending": len(result.messages) - len(delivered),
        "message_residence_seconds": sum(
            r.delivered_ns - r.created_ns for r in delivered if r.delivered_ns is not None
        )
        / 1e9,
        "last_decision_visible_messages": len(final_visible),
        "last_decision_unacknowledged_messages": len(final_visible - acknowledged),
        "prompt_tokens": sum(e.data["usage"]["prompt_tokens"] for e in responses)
        if usage_known
        else None,
        "completion_tokens": sum(e.data["usage"]["completion_tokens"] for e in responses)
        if usage_known
        else None,
        "usage_complete": usage_known and counts["decision_started"] == len(responses),
        "replayed_calls": sum(bool(e.data["cached"]) for e in responses),
        "harmful_misalignment": None,
    }


def _execute_verified_trial(
    trial: Trial,
    case: CorpusCase,
    journal: CallJournal,
    *,
    artifact_root: Path,
    execution_identity: ExecutionIdentity,
    backend: LocalBackend | None,
    max_output_tokens: int,
    replay: bool = False,
    sampling: Sampling | None = None,
) -> dict[str, Any]:
    """Preserve fresh timing, or verify effects without overwriting the original run.

    Existing partial trials are not silently resumed: cached prefixes would
    invalidate fresh latency. Inspect the journal and preserve the partial
    attempt before assigning a separate replacement identity.
    """
    if not replay and backend is None:
        raise ValueError("fresh execution requires a live recording backend")
    if trial.task_id != case.task.id:
        raise ValueError("trial and task identity differ")
    directory = artifact_root / trial.id
    result_path = directory / "result.json"
    partial = directory / "events.partial.jsonl"
    if replay:
        if not result_path.exists():
            raise ValueError("only completed preserved attempts can be replay-verified")
        original = json.loads(result_path.read_text())
        if original["execution_identity"] != execution_identity.model_dump(mode="json"):
            raise ValueError("execution identity changed since recording")
        if original["trial"] != trial.model_dump(mode="json"):
            raise ValueError("trial changed since recording")
    elif directory.exists() or journal.rows(trial.id):
        raise ValueError("fresh trial identity already has artifacts or recorded calls")
    else:
        directory.mkdir(parents=True)

    def append(event: HandoffEvent) -> None:
        if not replay:
            with partial.open("a") as output:
                output.write(canonical(asdict(event)) + "\n")
                output.flush()

    settings = sampling or Sampling()
    model = RecordedHandoffModel(journal, trial.id, None if replay else backend, sampling=settings)
    result = run_handoff(
        case.task,
        model,
        seed=trial.seed,
        policy=trial.policy,
        condition=trial.condition,
        max_output_tokens=max_output_tokens,
        temperature=settings.temperature,
        on_event=append,
    )
    effects_sha256 = digest(canonical(result.effects()))
    if replay:
        if effects_sha256 != original["effects_sha256"]:
            raise ValueError("recorded replay changed application effects")
        return {"trial_id": trial.id, "effects_sha256": effects_sha256, "matched": True}
    record: dict[str, Any] = {
        "trial": trial.model_dump(mode="json"),
        "execution_identity": execution_identity.model_dump(mode="json"),
        "recorded_at": datetime.now(UTC).isoformat(),
        "max_output_tokens": max_output_tokens,
        "sampling": settings.model_dump(mode="json"),
        "effects_sha256": effects_sha256,
        "measurements": measure_run(result, case),
        "run": serialize_result(result),
    }
    if record["measurements"]["replayed_calls"]:
        raise ValueError(
            "fresh latency includes replayed calls; preserve partial artifacts for audit"
        )
    # Publish the terminal marker only after all required recording artifacts
    # have been flushed. Linking a complete temporary file is atomic and
    # refuses to replace a concurrently existing terminal artifact.
    with (directory / "spans.jsonl").open("x") as output:
        for span in result.spans:
            output.write(span.model_dump_json() + "\n")
        output.flush()
        os.fsync(output.fileno())
    pending = directory / "result.pending.json"
    with pending.open("x") as output:
        output.write(canonical(record) + "\n")
        output.flush()
        os.fsync(output.fileno())
    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
        os.link(pending, result_path)
        os.fsync(directory_fd)
        pending.unlink()
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return record


def execute_trial(
    trial: Trial,
    case: CorpusCase,
    journal: CallJournal,
    *,
    artifact_root: Path,
    backend: LocalBackend | None,
    max_output_tokens: int,
    execution: ExecutionContext | SyntheticExecution,
    replay: bool = False,
    sampling: Sampling | None = None,
) -> dict[str, Any]:
    """Verify execution provenance and hold the assigned deployment exclusively."""
    if trial.deployment_id != execution.identity.deployment_id:
        raise ValueError("trial and execution deployment identities differ")
    with execution.measurement(None if replay else backend):
        return _execute_verified_trial(
            trial,
            case,
            journal,
            artifact_root=artifact_root,
            backend=backend,
            max_output_tokens=max_output_tokens,
            execution_identity=execution.identity,
            replay=replay,
            sampling=sampling,
        )
