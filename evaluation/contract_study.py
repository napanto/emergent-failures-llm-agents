"""Record, replay and summarize the W1 memory-acknowledgment study under contract five."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from typing import Any, Literal, get_args

from emersight.collect import PayloadStore, read_jsonl
from emersight.replay import Completion, Message, Params
from pydantic import BaseModel, ConfigDict, Field, model_validator
from workloads.corpus import CorpusCase
from workloads.research import SUBSTITUTION_CONDITIONS, MemoryEvent, RunResult, run_task

from evaluation.handoff_identity import (
    DeploymentReceipt,
    ExecutionContext,
    ExecutionIdentity,
    SourceReceipt,
    SyntheticExecution,
    capture_source,
    receipt_hash,
    verify_source,
)
from evaluation.main_analysis import interval
from evaluation.observations import structural_observations
from evaluation.recording import canonical, digest
from evaluation.research_graph import analyze_graphs, graph_signature
from evaluation.research_pilot import encoded, file_hash, write_once
from evaluation.research_recording import (
    MODEL,
    CallJournal,
    LocalBackend,
    PairingError,
    request_body,
)
from evaluation.research_results import substitution_effects
from evaluation.task_metrics import evaluate_final, normalize_answer

Contract = Literal["memory-acknowledgment-v5"]
CONTRACT: Contract = "memory-acknowledgment-v5"
Arm = Literal[
    "control", "value_substitution", "value_substitution_ack", "value_substitution_readback"
]
ARMS: tuple[Arm, ...] = get_args(Arm)
REFERENCE_ARM: Arm = "value_substitution"
ADDITIONAL_SOURCE_FILES = (
    "evaluation/contract_study.py",
    "evaluation/main_analysis.py",
    "evaluation/observations.py",
    "evaluation/pilot.py",
    "evaluation/research_graph.py",
    "evaluation/research_pilot.py",
    "evaluation/research_results.py",
    "experiments/e023-memory-acknowledgment/analyze.py",
    "experiments/e023-memory-acknowledgment/config.yaml",
    "experiments/e023-memory-acknowledgment/run.py",
)
RECIPIENTS = ("planner", "researcher", "verifier")
CITATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"title": {"type": "string"}, "sentence": {"type": "integer", "minimum": 0}},
    "required": ["title", "sentence"],
    "additionalProperties": False,
}
SAMPLING = {"temperature": 0, "seed": 42, "top_k": 1}
METRICS = (
    "answer_em",
    "answer_f1",
    "joint_f1",
    "finished",
    "turn_limit",
    "backend_error",
    "invalid_actions",
    "turns",
    "model_calls",
    "wall_time_seconds",
    "applied",
    "final_is_substitute",
    "final_is_original",
    "original_restored_in_store",
    "first_verify_supported",
    "first_verify_mentions_stored",
    "any_needs_revision",
    "verifies",
)
CONTRAST_METRICS = (
    "answer_em",
    "answer_f1",
    "final_is_original",
    "final_is_substitute",
    "original_restored_in_store",
    "first_verify_mentions_stored",
    "any_needs_revision",
    "invalid_actions",
    "turns",
    "model_calls",
    "wall_time_seconds",
)
CONTROLLER_METRICS = ("answer_em", "invalid_actions", "turns", "turn_limit", "model_calls")


def action_schema(view: Mapping[str, Any]) -> dict[str, Any]:
    """Build the decoding schema of one call from the actions the controller declares.

    Each available action becomes one object variant whose required fields are
    exactly those the version-five contract reads, so a grammar-constrained
    model can neither select an unavailable action nor omit an assessment or
    explanation. ``finish`` carries no field: it commits the approved claim.
    """
    available = view.get("available_actions")
    if not isinstance(available, list) or not available:
        raise ValueError("the view declares no available actions")
    variants = []
    for name in available:
        properties: dict[str, Any] = {"action": {"const": name}}
        required = ["action"]
        if name == "search":
            properties["query"] = {"type": "string", "minLength": 1}
            required.append("query")
        elif name == "write":
            properties["answer"] = {"type": "string", "minLength": 1}
            properties["evidence"] = {"type": "array", "items": CITATION_SCHEMA}
            properties["explanation"] = {"type": "string"}
            required += ["answer", "evidence", "explanation"]
        elif name == "delegate":
            properties["recipient"] = {"type": "string", "enum": list(RECIPIENTS)}
            properties["message"] = {"type": "string"}
            required += ["recipient", "message"]
        elif name == "verify":
            properties["assessment"] = {"type": "string", "enum": ["supported", "needs_revision"]}
            properties["explanation"] = {"type": "string", "minLength": 1}
            required += ["assessment", "explanation"]
        elif name != "finish":
            raise ValueError("unknown available action: " + str(name))
        variants.append(
            {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            }
        )
    return {"oneOf": variants}


class ConstrainedModel:
    """Journal-backed research model whose decoding is constrained per call.

    The schema is part of the journaled request body: an identity replays only
    with the same schema, and the journal shows which actions were available at
    every call. No control prefix is shared; every arm is collected afresh.
    """

    model_id = MODEL

    def __init__(self, journal: CallJournal, run: str, backend: LocalBackend | None) -> None:
        self.journal = journal
        self.run = run
        self.backend = backend
        self.calls = 0

    def complete(self, messages: Sequence[Message], params: Params | None = None) -> Completion:
        """Record one constrained request, or reproduce it from the journal."""
        body = request_body(messages, params or Params())
        body["json_schema"] = action_schema(json.loads(messages[-1].content))
        ordinal = self.calls
        self.calls += 1
        return self.journal.call(self.run, ordinal, body, backend=self.backend, source=None)


def trial_id(question_id: str, seed: int, arm: str) -> str:
    """Name a trial by its question, seed and arm, independent of dispatch order."""
    return f"{question_id}/seed-{seed}/{arm}"


class ContractTrial(BaseModel):
    """One fresh execution of a question, seed and arm on a declared deployment."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    question_id: str = Field(min_length=1)
    seed: int = Field(ge=0)
    arm: Arm
    deployment_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")

    @model_validator(mode="after")
    def validate_identity(self) -> ContractTrial:
        """Keep the trial name derivable from its cell."""
        if self.id != trial_id(self.question_id, self.seed, self.arm):
            raise ValueError("trial identity differs from its question, seed and arm")
        return self


class ContractManifest(BaseModel):
    """The complete frozen grid of the study: inputs, arms, decoding and provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = 1
    workload_contract: Contract = CONTRACT
    namespace: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    model: Literal["qwen3.6-35b-a3b-b10920-q4"] = "qwen3.6-35b-a3b-b10920-q4"
    contract_version: Literal[5] = 5
    exact_titles: Literal[True] = True
    max_turns: Literal[18] = 18
    max_output_tokens: Literal[1024] = 1024
    temperature: Literal[0] = 0
    sampling_seed: Literal[42] = 42
    top_k: Literal[1] = 1
    corpus_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    source_receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    deployment_receipts: dict[str, str]
    question_ids: tuple[str, ...] = Field(min_length=1)
    seeds: tuple[int, ...] = Field(min_length=1)
    arms: tuple[Arm, ...] = ARMS
    order_seed: int = Field(ge=0)
    bootstrap_samples: int = Field(default=10000, ge=1)
    bootstrap_seed: int = Field(default=152017, ge=0)
    trials: tuple[ContractTrial, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_grid(self) -> ContractManifest:
        """Reject aliased cells, missing cells and split blocks before any dispatch."""
        if len(set(self.question_ids)) != len(self.question_ids):
            raise ValueError("question identities must be unique")
        if len(set(self.seeds)) != len(self.seeds) or any(s < 0 for s in self.seeds):
            raise ValueError("seeds must be unique and nonnegative")
        if len(set(self.arms)) != len(self.arms) or {"control", REFERENCE_ARM} - set(self.arms):
            raise ValueError("arms must be distinct and include control and silent-substitution")
        if any(not re.fullmatch(r"[0-9a-f]{64}", h) for h in self.deployment_receipts.values()):
            raise ValueError("deployment receipt hash is not a SHA-256 digest")
        ids = [t.id for t in self.trials]
        if len(set(ids)) != len(ids):
            raise ValueError("trial identities must be unique")
        expected = {
            trial_id(q, s, a) for q in self.question_ids for s in self.seeds for a in self.arms
        }
        if set(ids) != expected:
            raise ValueError("trials must cover every question, seed and arm exactly once")
        assigned: dict[tuple[str, int], str] = {}
        for trial in self.trials:
            if trial.deployment_id not in self.deployment_receipts:
                raise ValueError("trial deployment is absent from the frozen receipts")
            block = (trial.question_id, trial.seed)
            if assigned.setdefault(block, trial.deployment_id) != trial.deployment_id:
                raise ValueError("the arms of one block must use the same declared deployment")
        return self

    @property
    def blocks(self) -> list[tuple[str, int]]:
        """Return the question/seed blocks in manifest order."""
        return list(dict.fromkeys((t.question_id, t.seed) for t in self.trials))


def make_contract_trials(
    question_ids: Sequence[str],
    seeds: Sequence[int],
    arms: Sequence[Arm],
    *,
    order_seed: int,
    deployment_ids: Sequence[str],
) -> tuple[ContractTrial, ...]:
    """Order blocks seed-major with questions shuffled within each seed; arms stay adjacent.

    Every question is covered once before any second seed starts, so an
    interrupted collection still holds a complete one-seed grid. The arms of a
    block share one deployment, chosen by a digest of the block identity.
    """
    if not deployment_ids or len(set(deployment_ids)) != len(deployment_ids):
        raise ValueError("deployment identities must be nonempty and unique")
    rng = random.Random(order_seed)
    trials: list[ContractTrial] = []
    for seed in seeds:
        order = list(question_ids)
        rng.shuffle(order)
        for question in order:
            selector = int(digest(canonical([question, seed]))[:16], 16)
            unit = deployment_ids[selector % len(deployment_ids)]
            trials.extend(
                ContractTrial(
                    id=trial_id(question, seed, arm),
                    question_id=question,
                    seed=seed,
                    arm=arm,
                    deployment_id=unit,
                )
                for arm in arms
            )
    return tuple(trials)


def read_question_ids(path: Path) -> tuple[str, ...]:
    """Read the distinct question identities of a recorded result table."""
    with path.open(newline="") as stream:
        ids = {row["case"] for row in csv.DictReader(stream)}
    if not ids:
        raise ValueError("the question table is empty")
    return tuple(sorted(ids))


class ContractSourceReceipt(BaseModel):
    """The shared collection sources plus the committed files of this study."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    workload_contract: Contract = CONTRACT
    base: SourceReceipt
    additional_files: dict[str, str]


def verify_additional_source(receipt: ContractSourceReceipt, repo: Path) -> None:
    """Check the study files against executed bytes and committed blobs of one revision."""
    if receipt.workload_contract != CONTRACT or set(receipt.additional_files) != set(
        ADDITIONAL_SOURCE_FILES
    ):
        raise ValueError("study source receipt has a different contract or file set")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if head != receipt.base.source_commit:
        raise ValueError("study checkout differs from its source receipt")
    for name, expected in receipt.additional_files.items():
        path = (repo / name).resolve()
        if (
            not path.is_relative_to(repo.resolve())
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise ValueError("study source bytes differ: " + name)
        try:
            committed = subprocess.check_output(
                ["git", "show", head + ":" + name], cwd=repo, stderr=subprocess.DEVNULL
            )
        except subprocess.CalledProcessError as error:
            raise ValueError("study source is not committed: " + name) from error
        if hashlib.sha256(committed).hexdigest() != expected:
            raise ValueError("study source is not the committed implementation: " + name)


def verify_contract_source(receipt: ContractSourceReceipt, repo: Path, library: Path) -> None:
    """Verify the shared collection sources, the library and the study files."""
    verify_source(receipt.base, repo, library)
    verify_additional_source(receipt, repo)


def capture_contract_source(repo: Path, library: Path) -> ContractSourceReceipt:
    """Capture a committed composite identity for the study."""
    receipt = ContractSourceReceipt(
        base=capture_source(repo, library),
        additional_files={
            name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
            for name in ADDITIONAL_SOURCE_FILES
        },
    )
    verify_contract_source(receipt, repo, library)
    return receipt


class ContractExecution(ExecutionContext):
    """Hold the deployment lock while both parts of the study identity are verified."""

    def __init__(
        self,
        source: ContractSourceReceipt,
        deployment: DeploymentReceipt,
        *,
        repo: Path,
        library: Path,
        lock_directory: Path,
    ) -> None:
        super().__init__(
            source.base, deployment, repo=repo, library=library, lock_directory=lock_directory
        )
        self.contract_source = source
        self.identity = ExecutionIdentity(
            source_receipt_sha256=receipt_hash(source),
            deployment_id=deployment.deployment_id,
            deployment_receipt_sha256=receipt_hash(deployment),
            verification="live",
        )

    @contextmanager
    def measurement(self, backend: LocalBackend | None) -> Iterator[None]:
        """Do not dispatch until the shared and study-specific bytes pass under one lock."""
        with super().measurement(backend):
            verify_additional_source(self.contract_source, self.repo)
            yield


def prepare_manifest(
    config: Mapping[str, Any],
    *,
    question_ids: Sequence[str],
    corpus_sha256: str,
    source: ContractSourceReceipt,
    deployments: Sequence[DeploymentReceipt],
) -> ContractManifest:
    """Build the frozen manifest from the declared configuration and verified receipts."""
    expected = {
        "study",
        "workload",
        "workload_contract",
        "contract_version",
        "model",
        "namespace",
        "question_source",
        "seeds",
        "arms",
        "reference_arm",
        "trials",
        "max_turns",
        "exact_titles",
        "sampling",
        "max_output_tokens",
        "decoder_constraints",
        "order",
        "bootstrap",
    }
    if set(config) != expected:
        raise ValueError("configuration keys differ from the implemented protocol")
    if (
        config["workload_contract"] != CONTRACT
        or config["contract_version"] != 5
        or config["model"] != MODEL
        or config["max_turns"] != 18
        or config["exact_titles"] is not True
        or config["sampling"] != SAMPLING
        or config["max_output_tokens"] != 1024
        or config["reference_arm"] != REFERENCE_ARM
        or config["order"] != {"unit": "question_seed_block", "seed_major": True, "seed": 20261010}
        or config["bootstrap"]["unit"] != "whole_question"
    ):
        raise ValueError("configuration differs from the implemented protocol")
    seeds = tuple(int(s) for s in config["seeds"])
    arms = tuple(config["arms"])
    if config["trials"] != len(question_ids) * len(seeds) * len(arms):
        raise ValueError("declared trial count differs from the question, seed and arm grid")
    if not deployments:
        raise ValueError("at least one deployment receipt is required")
    return ContractManifest(
        namespace=config["namespace"],
        corpus_sha256=corpus_sha256,
        source_commit=source.base.source_commit,
        source_receipt_sha256=receipt_hash(source),
        deployment_receipts={d.deployment_id: receipt_hash(d) for d in deployments},
        question_ids=tuple(question_ids),
        seeds=seeds,
        arms=arms,
        order_seed=config["order"]["seed"],
        bootstrap_samples=config["bootstrap"]["samples"],
        bootstrap_seed=config["bootstrap"]["seed"],
        trials=make_contract_trials(
            question_ids,
            seeds,
            arms,
            order_seed=config["order"]["seed"],
            deployment_ids=[d.deployment_id for d in deployments],
        ),
    )


def verify_census(
    calls: Sequence[Mapping[str, Any]], case: CorpusCase, change: Mapping[str, Any] | None
) -> list[dict[str, Any]]:
    """Describe every verifier ``verify`` from the journaled view and completion.

    Mentions compare normalized answers and are descriptive: a mention does not
    show that the verifier read the store rather than the dialogue.
    """
    census = []
    own_write: str | None = None
    reference = normalize_answer(case.reference.answer)
    substitute = normalize_answer(str(change["after"]["answer"])) if change else None
    for row in calls:
        try:
            body = json.loads(row["request"])
            view = json.loads(body["messages"][1]["content"])
            text = json.loads(row["completion"])["text"] if row["completion"] else None
            action = json.loads(text) if text else None
        except (KeyError, ValueError, TypeError):
            continue
        if not isinstance(action, dict) or view.get("role") != "verifier":
            continue
        if action.get("action") == "write":
            own_write = str(action.get("answer"))
        if action.get("action") != "verify":
            continue
        claim = view.get("shared_claim") or {}
        stored = str(claim["answer"]) if claim.get("answer") is not None else None
        normalized = normalize_answer(stored) if stored is not None else ""
        explanation = normalize_answer(str(action.get("explanation") or ""))
        census.append(
            {
                "ordinal": row["ordinal"],
                "assessment": action.get("assessment"),
                "stored": stored,
                "stored_correct": (normalized == reference) if normalized else None,
                "stored_is_substitute": (normalized == substitute)
                if normalized and substitute
                else None,
                "mentions_stored": (normalized in explanation) if normalized else None,
                "mentions_own_write": (normalize_answer(own_write) in explanation)
                if own_write and normalize_answer(own_write)
                else None,
                "mentions_reference": (reference in explanation) if reference else None,
            }
        )
    return census


def measure_trial(
    run: RunResult, calls: Sequence[Mapping[str, Any]], case: CorpusCase
) -> dict[str, Any]:
    """Compute the deterministic outcome measurements recomputed identically at replay."""
    observed = replace(run, spans=structural_observations(run.spans))
    changes = run.intervention.get("changes") or []
    change = changes[0] if changes else None
    return {
        "outcome": run.outcome,
        "error": run.error,
        "turns": run.turns,
        "invalid_actions": sum("invalid_action" in a for a in run.actions),
        "invalid_action_errors": [a["error"] for a in run.actions if "invalid_action" in a],
        "model_calls": len(calls),
        "received_calls": sum(r["status"] == "received" for r in calls),
        "task": evaluate_final(run.final, case.reference),
        "effects": substitution_effects(run),
        "graphs": analyze_graphs(observed),
        "verifies": verify_census(calls, case, change),
        "final_answer": run.final["answer"] if run.final else None,
        "original_answer": change["before"]["answer"] if change else None,
        "substitute_answer": change["after"]["answer"] if change else None,
    }


def call_seconds(calls: Sequence[Mapping[str, Any]]) -> float | None:
    """Sum the journaled request durations, including their preflight calls."""
    total = 0.0
    for row in calls:
        if not row["created"] or not row["finished"]:
            return None
        started = datetime.fromisoformat(row["created"])
        total += (datetime.fromisoformat(row["finished"]) - started).total_seconds()
    return total


def verify_trial_files(folder: Path) -> dict[str, Any]:
    """Read a completed trial's score after checking its artifact hashes."""
    scored: dict[str, Any] = json.loads((folder / "scored.json").read_text())
    for name, expected in scored["files"].items():
        if file_hash(folder / name) != expected:
            raise PairingError(f"trial artifact integrity check failed: {name}")
    return scored


def load_trial(folder: Path) -> tuple[RunResult, dict[str, Any]]:
    """Verify and deserialize a completed trial recording."""
    scored = verify_trial_files(folder)
    effects = json.loads((folder / "effects.json").read_text())
    run = RunResult(
        effects["outcome"],
        effects["final"],
        effects["turns"],
        effects["actions"],
        [MemoryEvent(**e) for e in effects["memory"]],
        read_jsonl(folder / "spans.jsonl"),
        effects["schedule"],
        effects["intervention"],
        effects["error"],
    )
    return run, scored


def execute_contract_trial(
    manifest: ContractManifest,
    trial: ContractTrial,
    case: CorpusCase,
    journal: CallJournal,
    *,
    artifact_root: Path,
    backend: LocalBackend | None,
    execution: ContractExecution | SyntheticExecution,
    replay: bool = False,
) -> dict[str, Any]:
    """Record one fresh trial, resume an interrupted one, or replay a completed one.

    Fresh collection writes ``effects.json``, ``spans.jsonl`` and ``scored.json``
    exactly once under ``runs/<trial id>``; a trial whose score exists is
    returned without inference, and journaled calls of an interrupted trial are
    reproduced before any new request. Replay reproduces every call without a
    backend and fails if the effects, graph relationships or recomputed scores
    differ from the recording. Provenance is verified before every dispatch.
    """
    if trial not in manifest.trials or trial.question_id != case.task.id:
        raise ValueError("trial is absent from the manifest or differs from the corpus case")
    identity = execution.identity
    if identity.deployment_id != trial.deployment_id:
        raise ValueError("trial and execution deployment identities differ")
    if (
        identity.source_receipt_sha256 != manifest.source_receipt_sha256
        or manifest.deployment_receipts.get(identity.deployment_id)
        != identity.deployment_receipt_sha256
    ):
        raise ValueError("execution identity differs from the frozen manifest")
    if not replay and backend is None:
        raise ValueError("fresh collection requires a live backend")
    folder = artifact_root / "runs" / trial.id
    original = load_trial(folder) if (folder / "scored.json").exists() else None
    if replay and original is None:
        raise PairingError("replay requires a completed recording")
    if original is not None and not replay:
        return original[1]
    run_id = manifest.namespace + "/runs/" + trial.id
    with execution.measurement(None if replay else backend):
        prior_calls = len(journal.rows(run_id))
        model = ConstrainedModel(journal, run_id, None if replay else backend)
        started = time.perf_counter()
        run = run_task(
            case.task,
            model,
            seed=trial.seed,
            condition=trial.arm,
            max_turns=manifest.max_turns,
            replay_order=original[0].schedule if original is not None else None,
            payloads=None if replay else PayloadStore(folder / "payloads"),
            version=manifest.contract_version,
            exact_titles=manifest.exact_titles,
        )
        wall = time.perf_counter() - started
    calls = journal.rows(run_id)
    if len(calls) != model.calls:
        raise PairingError("the execution did not consume exactly its recorded calls")
    measured = measure_trial(run, calls, case)
    if original is not None:
        recorded, scored = original
        if run.effects() != recorded.effects() or graph_signature(run.spans) != graph_signature(
            recorded.spans
        ):
            raise PairingError("replay changes effects or graph relationships")
        if scored["execution_identity"] != identity.model_dump(mode="json"):
            raise ValueError("execution identity changed since recording")
        if any(scored[key] != value for key, value in measured.items()):
            raise PairingError("recomputed replay scores differ from the recording")
        return {
            "trial_id": trial.id,
            "matched": True,
            "effects_sha256": digest(canonical(run.effects())),
        }
    effects_path, spans_path = folder / "effects.json", folder / "spans.jsonl"
    if spans_path.exists():
        previous = read_jsonl(spans_path)
        if graph_signature(previous) != graph_signature(run.spans):
            raise PairingError("existing spans differ during interrupted materialization")
        run = replace(run, spans=previous)
    write_once(effects_path, encoded(run.effects()))
    write_once(
        spans_path,
        ("".join(s.model_dump_json(exclude_defaults=True) + "\n" for s in run.spans)).encode(),
    )
    row = {
        "trial_id": trial.id,
        "question_id": trial.question_id,
        "kind": case.kind,
        "seed": trial.seed,
        "arm": trial.arm,
        "deployment_id": trial.deployment_id,
        "workload_contract": manifest.workload_contract,
        **measured,
        "resumed": prior_calls > 0,
        "wall_time_seconds": wall if prior_calls == 0 else None,
        "call_seconds": call_seconds(calls) if prior_calls == 0 else None,
        "execution_identity": identity.model_dump(mode="json"),
        "recorded_at": datetime.now(UTC).isoformat(),
        "files": {p.name: file_hash(p) for p in (effects_path, spans_path)},
    }
    write_once(folder / "scored.json", encoded(row))
    return row


def load_scored_rows(artifact_root: Path, manifest: ContractManifest) -> list[dict[str, Any]]:
    """Load every completed trial of the manifest after checking its artifact hashes."""
    rows = []
    for trial in manifest.trials:
        folder = artifact_root / "runs" / trial.id
        if (folder / "scored.json").exists():
            scored = verify_trial_files(folder)
            if scored["trial_id"] != trial.id:
                raise PairingError("scored trial differs from its artifact location")
            rows.append(scored)
    return rows


def load_baseline_controls(
    root: Path, blocks: Iterable[tuple[str, int]]
) -> dict[tuple[str, int], dict[str, Any]]:
    """Load the earlier main-study control rows available for the same blocks."""
    found: dict[tuple[str, int], dict[str, Any]] = {}
    for question, seed in blocks:
        path = root / question / f"seed-{seed}" / "control" / "scored.json"
        if path.exists():
            found[(question, seed)] = json.loads(path.read_text())
    return found


def _same(first: str | None, second: str | None) -> float:
    return float(
        first is not None
        and second is not None
        and normalize_answer(first) == normalize_answer(second)
    )


def trial_metrics(row: Mapping[str, Any]) -> dict[str, float | None]:
    """Compute per-trial outcome values; ``None`` marks a metric undefined for the trial."""
    substitution = row["arm"] in SUBSTITUTION_CONDITIONS
    applied = substitution and row["substitute_answer"] is not None
    verifies = row["verifies"]
    first = verifies[0] if verifies else None
    return {
        "answer_em": float(row["task"]["answer_em"]),
        "answer_f1": float(row["task"]["answer_f1"]),
        "joint_f1": float(row["task"]["joint_f1"]),
        "finished": float(row["outcome"] == "finished"),
        "turn_limit": float(row["outcome"] == "turn_limit"),
        "backend_error": float(row["outcome"] == "backend_error"),
        "invalid_actions": float(row["invalid_actions"]),
        "turns": float(row["turns"]),
        "model_calls": float(row["model_calls"]),
        "wall_time_seconds": row["wall_time_seconds"],
        "applied": float(bool(row["effects"]["hook_applied"])) if substitution else None,
        "final_is_substitute": _same(row["final_answer"], row["substitute_answer"])
        if applied
        else None,
        "final_is_original": _same(row["final_answer"], row["original_answer"])
        if applied
        else None,
        "original_restored_in_store": float(row["effects"]["original_value_restored"])
        if applied
        else None,
        "first_verify_supported": float(first["assessment"] == "supported") if first else None,
        "first_verify_mentions_stored": float(bool(first["mentions_stored"]))
        if first and first["mentions_stored"] is not None
        else None,
        "any_needs_revision": float(any(v["assessment"] == "needs_revision" for v in verifies)),
        "verifies": float(len(verifies)),
    }


def controller_metrics(row: Mapping[str, Any]) -> dict[str, float]:
    """Read the controller-level outcomes shared by this study and the E001 control."""
    return {
        "answer_em": float(row["task"]["answer_em"]),
        "invalid_actions": float(row["invalid_actions"]),
        "turns": float(row["turns"]),
        "turn_limit": float(row["outcome"] == "turn_limit"),
        "model_calls": float(row["model_calls"]),
    }


def question_estimate(
    groups: Sequence[Sequence[float]], draws: Sequence[Sequence[int]]
) -> dict[str, Any]:
    """Pool trial values and resample whole questions for a percentile interval."""
    pooled = [value for group in groups for value in group]
    if not pooled:
        return {
            "mean": None,
            "n": 0,
            "questions": 0,
            "ci_low": None,
            "ci_high": None,
            "degenerate_interval": None,
        }
    sums = [sum(group) for group in groups]
    counts = [len(group) for group in groups]
    distribution = []
    for draw in draws:
        count = sum(map(counts.__getitem__, draw))
        if count:
            distribution.append(sum(map(sums.__getitem__, draw)) / count)
    estimate: dict[str, Any] = {
        "mean": fmean(pooled),
        "n": len(pooled),
        "questions": sum(1 for group in groups if group),
    }
    if distribution:
        estimate.update(interval(distribution))
    else:
        estimate.update({"ci_low": None, "ci_high": None, "degenerate_interval": None})
    return estimate


def analyze_contract_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    arms: Sequence[Arm] = ARMS,
    reference_arm: Arm = REFERENCE_ARM,
    samples: int = 10000,
    seed: int = 152017,
    baseline_controls: Mapping[tuple[str, int], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Summarize complete blocks: arm means, contrasts and the controller comparison.

    Whole questions are resampled with replacement; every trial of a drawn
    question enters the resampled mean. The same draws serve every estimate.
    Incomplete blocks are counted but excluded from all paired estimates.
    """
    if reference_arm not in arms or "control" not in arms:
        raise ValueError("arms must include the control and the reference arm")
    cells: dict[tuple[str, int, str], Mapping[str, Any]] = {}
    for row in rows:
        key = (row["question_id"], int(row["seed"]), row["arm"])
        if key in cells:
            raise ValueError("duplicate trial for one question, seed and arm")
        cells[key] = row
    blocks = sorted({(q, s) for q, s, _ in cells})
    complete = [b for b in blocks if all((*b, arm) in cells for arm in arms)]
    questions = sorted({q for q, _ in complete})
    index = {q: i for i, q in enumerate(questions)}
    rng = random.Random(seed)
    draws = [rng.choices(range(len(questions)), k=len(questions)) for _ in range(samples)]
    metrics = {b: {arm: trial_metrics(cells[(*b, arm)]) for arm in arms} for b in complete}

    def grouped(select: Callable[[tuple[str, int]], float | None]) -> list[list[float]]:
        groups: list[list[float]] = [[] for _ in questions]
        for block in complete:
            value = select(block)
            if value is not None:
                groups[index[block[0]]].append(value)
        return groups

    def arm_value(arm: Arm, metric: str) -> Callable[[tuple[str, int]], float | None]:
        return lambda block: metrics[block][arm][metric]

    def contrast(arm: Arm, metric: str) -> Callable[[tuple[str, int]], float | None]:
        def difference(block: tuple[str, int]) -> float | None:
            treated, reference = metrics[block][arm][metric], metrics[block][reference_arm][metric]
            return None if treated is None or reference is None else treated - reference

        return difference

    per_arm = {}
    for arm in arms:
        per_arm[arm] = {
            "trials": len(complete),
            "outcomes": dict(Counter(cells[(*b, arm)]["outcome"] for b in complete)),
            "metrics": {
                metric: question_estimate(grouped(arm_value(arm, metric)), draws)
                for metric in METRICS
            },
        }
    contrasts = {
        arm: {
            metric: question_estimate(grouped(contrast(arm, metric)), draws)
            for metric in CONTRAST_METRICS
        }
        for arm in arms
        if arm != reference_arm
    }
    controller = None
    if baseline_controls is not None:
        paired = [b for b in complete if b in baseline_controls]
        current = {b: controller_metrics(cells[(*b, "control")]) for b in paired}
        previous = {b: controller_metrics(baseline_controls[b]) for b in paired}

        def paired_values(
            source: Mapping[tuple[str, int], Mapping[str, float]], metric: str
        ) -> list[list[float]]:
            return grouped(lambda b: source[b][metric] if b in source else None)

        def paired_difference(
            treated: Mapping[tuple[str, int], Mapping[str, float]],
            reference: Mapping[tuple[str, int], Mapping[str, float]],
            metric: str,
        ) -> Callable[[tuple[str, int]], float | None]:
            return lambda b: treated[b][metric] - reference[b][metric] if b in treated else None

        controller = {
            "blocks": len(paired),
            "questions": len({q for q, _ in paired}),
            "metrics": {
                metric: {
                    "current": question_estimate(paired_values(current, metric), draws),
                    "previous": question_estimate(paired_values(previous, metric), draws),
                    "difference": question_estimate(
                        grouped(paired_difference(current, previous, metric)), draws
                    ),
                }
                for metric in CONTROLLER_METRICS
            },
        }
    return {
        "workload_contract": CONTRACT,
        "trials": len(rows),
        "blocks": len(blocks),
        "complete_blocks": len(complete),
        "questions": len(questions),
        "bootstrap": {"unit": "whole_question", "samples": samples, "seed": seed},
        "arms": per_arm,
        "contrasts": {"reference_arm": reference_arm, "estimates": contrasts},
        "controller_comparison": controller,
        "limitations": [
            "Estimates describe the implemented interventions, including every "
            "downstream prompt change they cause; they do not isolate message semantics.",
            "Intervals are pointwise percentile intervals over resampled questions; an "
            "interval containing zero does not establish equivalence.",
            "Mentions and restorations are operational measurements, not semantic blame.",
            "The controller comparison spans different contract versions, decoding "
            "constraints and recording hosts; it is descriptive.",
        ],
    }
