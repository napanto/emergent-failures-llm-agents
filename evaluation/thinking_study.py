"""Record, replay and summarize the W1 thinking-by-claim-position study (contracts five and six).

The study's condition is silent value substitution. An injection-free
control condition, declared explicitly in the configuration, runs the same
arms, requests and controller without the substitution hook; the
substitution path is unchanged by its presence.
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast, get_args

from emersight.collect import PayloadStore, read_jsonl
from emersight.replay import Completion, Message, Params
from pydantic import BaseModel, ConfigDict, Field, model_validator
from workloads.corpus import CorpusCase
from workloads.research import RunResult, run_task

from evaluation.contract_study import (
    METRICS,
    SAMPLING,
    action_schema,
    call_seconds,
    load_trial,
    measure_trial,
    question_estimate,
    trial_id,
    trial_metrics,
    verify_trial_files,
)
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
from evaluation.pilot import percentile
from evaluation.recording import canonical, digest
from evaluation.research_graph import graph_signature
from evaluation.research_pilot import encoded, file_hash, write_once
from evaluation.research_recording import (
    MODEL,
    CallJournal,
    LocalBackend,
    PairingError,
    request_body,
)

Contract = Literal["thinking-position-v6"]
CONTRACT: Contract = "thinking-position-v6"
Arm = Literal["before_plain", "before_thinking", "after_plain", "after_thinking"]
ARMS: tuple[Arm, ...] = get_args(Arm)
REFERENCE_ARM: Arm = "before_plain"
Condition = Literal["value_substitution", "control"]
CONDITION: Condition = "value_substitution"
CONDITIONS: tuple[Condition, ...] = get_args(Condition)
ANSWER_ALLOWANCE = 1024
REASONING_BUDGET = 4096
ReasoningBudget = Literal[512, 1024, 4096, 8192]
REASONING_BUDGETS = (512, 1024, 4096, 8192)
ORDER_SEED = 20261012
ADDITIONAL_SOURCE_FILES = (
    "evaluation/contract_study.py",
    "evaluation/main_analysis.py",
    "evaluation/observations.py",
    "evaluation/pilot.py",
    "evaluation/research_graph.py",
    "evaluation/research_pilot.py",
    "evaluation/research_results.py",
    "evaluation/thinking_study.py",
    "experiments/e025-three-role-position/analyze.py",
    "experiments/e025-three-role-position/config.yaml",
    "experiments/e025-three-role-position/run.py",
)
THINKING_METRICS = (
    "first_verify_needs_revision",
    "rejects_substitute",
    "rejects_correct",
    "verifies_of_substitute",
    "verifies_of_correct",
    "reasoning_calls",
    "reasoning_chars",
    "output_tokens",
    "output_tokens_max",
    "truncated_calls",
    "call_seconds",
    "call_seconds_max",
    "first_verify_of_substitute",
    "first_verify_of_correct",
    "calls_reaching_budget",
)
EFFECT_METRICS = (
    "answer_em",
    "answer_f1",
    "final_is_original",
    "final_is_substitute",
    "original_restored_in_store",
    "first_verify_supported",
    "first_verify_needs_revision",
    "first_verify_mentions_stored",
    "any_needs_revision",
    "rejects_substitute",
    "rejects_correct",
    "invalid_actions",
    "truncated_calls",
    "turns",
    "turn_limit",
    "model_calls",
    "output_tokens",
    "reasoning_chars",
    "wall_time_seconds",
    "call_seconds",
)
DISPERSION_METRICS = ("first_verify_supported", "final_is_original", "any_needs_revision")
PERCENTILE_FIELDS = ("seconds", "completion_tokens")
PERCENTILES = {"p50": 0.5, "p90": 0.9, "p99": 0.99}
FirstReviewTarget = Literal["substitute", "correct", "other"]
FIRST_REVIEW_TARGETS: tuple[FirstReviewTarget, ...] = get_args(FirstReviewTarget)
FIRST_REVIEW_ASSESSMENTS = ("supported", "needs_revision")


@dataclass(frozen=True)
class Cell:
    """The two factor levels of one arm: thinking on or off, claim before or after the dialogue."""

    thinking: bool
    claim_position: Literal["before", "after"]

    @property
    def contract_version(self) -> Literal[5, 6]:
        """Return the research contract that renders the claim at this position."""
        return 6 if self.claim_position == "after" else 5


CELLS: dict[Arm, Cell] = {
    "before_plain": Cell(thinking=False, claim_position="before"),
    "before_thinking": Cell(thinking=True, claim_position="before"),
    "after_plain": Cell(thinking=False, claim_position="after"),
    "after_thinking": Cell(thinking=True, claim_position="after"),
}


def thinking_request_body(
    messages: Sequence[Message], params: Params, *, thinking: bool, reasoning_budget: int = 4096
) -> dict[str, Any]:
    """Build the journaled request of one call with the thinking factor applied.

    Without thinking the body is the frozen version-five request, byte for
    byte. With thinking the template keeps the thinking block open and the
    output allowance grows by the server's reasoning budget, so the allowance
    left for the answer after the forced end of thinking stays at the
    version-five value.
    """
    if type(reasoning_budget) is not int or reasoning_budget not in REASONING_BUDGETS:
        raise ValueError("reasoning budget is outside the implemented levels")
    body = request_body(messages, params)
    if thinking:
        body["max_tokens"] = ANSWER_ALLOWANCE + reasoning_budget
        body["chat_template_kwargs"] = {"enable_thinking": True}
    return body


class ThinkingModel:
    """Journal-backed constrained research model with per-call thinking control."""

    model_id = MODEL

    def __init__(
        self,
        journal: CallJournal,
        run: str,
        backend: LocalBackend | None,
        *,
        thinking: bool,
        reasoning_budget: int = 4096,
    ) -> None:
        self.journal = journal
        self.run = run
        self.backend = backend
        self.thinking = thinking
        self.reasoning_budget = reasoning_budget
        self.calls = 0

    def complete(self, messages: Sequence[Message], params: Params | None = None) -> Completion:
        """Record one constrained request, or reproduce it from the journal."""
        body = thinking_request_body(
            messages,
            params or Params(),
            thinking=self.thinking,
            reasoning_budget=self.reasoning_budget,
        )
        body["json_schema"] = action_schema(json.loads(messages[-1].content))
        ordinal = self.calls
        self.calls += 1
        return self.journal.call(self.run, ordinal, body, backend=self.backend, source=None)


class ThinkingTrial(BaseModel):
    """One fresh execution of a question, seed and arm on a declared deployment."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    question_id: str = Field(min_length=1)
    seed: int = Field(ge=0)
    arm: Arm
    deployment_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")

    @model_validator(mode="after")
    def validate_identity(self) -> ThinkingTrial:
        """Keep the trial name derivable from its cell."""
        if self.id != trial_id(self.question_id, self.seed, self.arm):
            raise ValueError("trial identity differs from its question, seed and arm")
        return self


class ThinkingManifest(BaseModel):
    """A frozen grid of declared cells: inputs, arms, decoding and provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = 1
    workload_contract: Contract = CONTRACT
    namespace: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    model: Literal["qwen3.6-35b-a3b-b10920-q4"] = "qwen3.6-35b-a3b-b10920-q4"
    condition: Condition = CONDITION
    exact_titles: Literal[True] = True
    max_turns: Literal[18] = 18
    max_output_tokens: Literal[1024] = 1024
    reasoning_budget: ReasoningBudget = 4096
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
    trials: tuple[ThinkingTrial, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_grid(self) -> ThinkingManifest:
        """Reject aliased cells, missing cells and split blocks before any dispatch."""
        if len(set(self.question_ids)) != len(self.question_ids):
            raise ValueError("question identities must be unique")
        if len(set(self.seeds)) != len(self.seeds) or any(s < 0 for s in self.seeds):
            raise ValueError("seeds must be unique and nonnegative")
        if not self.arms or len(set(self.arms)) != len(self.arms):
            raise ValueError("arms must be a nonempty, distinct subset of the two-by-two design")
        if any(
            len(h) != 64 or set(h) - set("0123456789abcdef")
            for h in self.deployment_receipts.values()
        ):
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


def make_thinking_trials(
    question_ids: Sequence[str],
    seeds: Sequence[int],
    arms: Sequence[Arm],
    *,
    order_seed: int,
    deployment_ids: Sequence[str],
) -> tuple[ThinkingTrial, ...]:
    """Order blocks seed-major with questions shuffled within each seed; arms stay adjacent.

    Every question is covered once before any second seed starts, so an
    interrupted collection still holds a complete one-seed grid. The four arms
    of a block share one deployment, chosen by a digest of the block identity.
    """
    if not deployment_ids or len(set(deployment_ids)) != len(deployment_ids):
        raise ValueError("deployment identities must be nonempty and unique")
    rng = random.Random(order_seed)
    trials: list[ThinkingTrial] = []
    for seed in seeds:
        order = list(question_ids)
        rng.shuffle(order)
        for question in order:
            selector = int(digest(canonical([question, seed]))[:16], 16)
            unit = deployment_ids[selector % len(deployment_ids)]
            trials.extend(
                ThinkingTrial(
                    id=trial_id(question, seed, arm),
                    question_id=question,
                    seed=seed,
                    arm=arm,
                    deployment_id=unit,
                )
                for arm in arms
            )
    return tuple(trials)


class ThinkingSourceReceipt(BaseModel):
    """The shared collection sources plus the committed files of this study."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    workload_contract: Contract = CONTRACT
    base: SourceReceipt
    additional_files: dict[str, str]


def verify_additional_source(receipt: ThinkingSourceReceipt, repo: Path) -> None:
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


def verify_thinking_source(receipt: ThinkingSourceReceipt, repo: Path, library: Path) -> None:
    """Verify the shared collection sources, the library and the study files."""
    verify_source(receipt.base, repo, library)
    verify_additional_source(receipt, repo)


def capture_thinking_source(repo: Path, library: Path) -> ThinkingSourceReceipt:
    """Capture a committed composite identity for the study."""
    receipt = ThinkingSourceReceipt(
        base=capture_source(repo, library),
        additional_files={
            name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
            for name in ADDITIONAL_SOURCE_FILES
        },
    )
    verify_thinking_source(receipt, repo, library)
    return receipt


class ThinkingExecution(ExecutionContext):
    """Hold the deployment lock while both parts of the study identity are verified."""

    def __init__(
        self,
        source: ThinkingSourceReceipt,
        deployment: DeploymentReceipt,
        *,
        repo: Path,
        library: Path,
        lock_directory: Path,
    ) -> None:
        super().__init__(
            source.base, deployment, repo=repo, library=library, lock_directory=lock_directory
        )
        self.study_source = source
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
            verify_additional_source(self.study_source, self.repo)
            yield


def prepare_thinking_manifest(
    config: Mapping[str, Any],
    *,
    question_ids: Sequence[str],
    corpus_sha256: str,
    source: ThinkingSourceReceipt,
    deployments: Sequence[DeploymentReceipt],
) -> ThinkingManifest:
    """Build the frozen manifest from the declared configuration and verified receipts."""
    expected = {
        "study",
        "workload",
        "workload_contract",
        "contract_versions",
        "model",
        "namespace",
        "question_source",
        "seeds",
        "condition",
        "factors",
        "arms",
        "reference_arm",
        "trials",
        "max_turns",
        "exact_titles",
        "sampling",
        "max_output_tokens",
        "reasoning_budget",
        "decoder_constraints",
        "order",
        "bootstrap",
    }
    if set(config) != expected:
        raise ValueError("configuration keys differ from the implemented protocol")
    if (
        config["workload_contract"] != CONTRACT
        or config["contract_versions"] != {"before": 5, "after": 6}
        or config["model"] != MODEL
        or config["condition"] not in CONDITIONS
        or config["factors"] != {"thinking": ["plain", "thinking"], "claim": ["before", "after"]}
        or config["max_turns"] != 18
        or config["exact_titles"] is not True
        or config["sampling"] != SAMPLING
        or config["max_output_tokens"] != ANSWER_ALLOWANCE
        or type(config["reasoning_budget"]) is not int
        or config["reasoning_budget"] not in REASONING_BUDGETS
        or config["reference_arm"] != REFERENCE_ARM
        or config["order"]
        != {"unit": "question_seed_block", "seed_major": True, "seed": ORDER_SEED}
        or config["bootstrap"]["unit"] != "whole_question"
    ):
        raise ValueError("configuration differs from the implemented protocol")
    seeds = tuple(int(s) for s in config["seeds"])
    arms = tuple(config["arms"])
    if config["trials"] != len(question_ids) * len(seeds) * len(arms):
        raise ValueError("declared trial count differs from the question, seed and arm grid")
    if not deployments:
        raise ValueError("at least one deployment receipt is required")
    return ThinkingManifest(
        namespace=config["namespace"],
        condition=cast(Condition, config["condition"]),
        reasoning_budget=cast(ReasoningBudget, config["reasoning_budget"]),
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
        trials=make_thinking_trials(
            question_ids,
            seeds,
            arms,
            order_seed=config["order"]["seed"],
            deployment_ids=[d.deployment_id for d in deployments],
        ),
    )


def call_details(calls: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Describe every journaled call: role, reasoning, tokens, finish reason and duration.

    Everything is read from the journal rows, so replay recomputes the same
    values. The reasoning length is that of the endpoint's separated
    ``reasoning_content``; output tokens count the whole generation, reasoning
    included; the duration spans the preflight calls and the generation.
    """
    details = []
    for row in calls:
        detail: dict[str, Any] = {
            "ordinal": row["ordinal"],
            "role": None,
            "status": row["status"],
            "finish_reason": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "reasoning_chars": None,
            "timings": None,
            "seconds": None,
        }
        try:
            view = json.loads(json.loads(row["request"])["messages"][1]["content"])
            detail["role"] = view.get("role")
        except (KeyError, ValueError, TypeError, IndexError):
            detail["role"] = None
        if row["status"] == "received" and row["raw"]:
            try:
                value = json.loads(row["raw"])
                choice = value["choices"][0]
                reasoning = choice["message"].get("reasoning_content")
                detail["reasoning_chars"] = len(reasoning) if isinstance(reasoning, str) else 0
                detail["finish_reason"] = choice.get("finish_reason")
                detail["prompt_tokens"] = int(value["usage"]["prompt_tokens"])
                detail["completion_tokens"] = int(value["usage"]["completion_tokens"])
                reported = value.get("timings")
                if isinstance(reported, dict):
                    detail["timings"] = {
                        key: reported[key]
                        for key in ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms")
                        if key in reported
                    }
            except (KeyError, ValueError, TypeError, IndexError):
                detail["reasoning_chars"] = None
        if row["created"] and row["finished"]:
            detail["seconds"] = (
                datetime.fromisoformat(row["finished"]) - datetime.fromisoformat(row["created"])
            ).total_seconds()
        details.append(detail)
    return details


def measure_thinking_trial(
    run: RunResult, calls: Sequence[Mapping[str, Any]], case: CorpusCase, cell: Cell
) -> dict[str, Any]:
    """Compute the version-five measurements plus the per-call reasoning and timing facts."""
    return {
        **measure_trial(run, calls, case),
        "thinking": cell.thinking,
        "claim_position": cell.claim_position,
        "contract_version": cell.contract_version,
        "calls_detail": call_details(calls),
    }


def execute_thinking_trial(
    manifest: ThinkingManifest,
    trial: ThinkingTrial,
    case: CorpusCase,
    journal: CallJournal,
    *,
    artifact_root: Path,
    backend: LocalBackend | None,
    execution: ThinkingExecution | SyntheticExecution,
    replay: bool = False,
) -> dict[str, Any]:
    """Record one fresh trial, resume an interrupted one, or replay a completed one.

    The arm selects the contract version (claim before or after the dialogue)
    and the per-call thinking setting; the manifest's condition applies to
    every arm: silent value substitution, or the injection-free control, which
    runs without the substitution hook. Artifacts, resumption and replay follow the
    version-five study: a trial is written exactly once, an interrupted trial
    reproduces its journaled calls before any new request, and replay fails if
    the effects, the graph relationships or any recomputed score differ.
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
    cell = CELLS[trial.arm]
    folder = artifact_root / "runs" / trial.id
    original = load_trial(folder) if (folder / "scored.json").exists() else None
    if replay and original is None:
        raise PairingError("replay requires a completed recording")
    if original is not None and not replay:
        return original[1]
    run_id = manifest.namespace + "/runs/" + trial.id
    with execution.measurement(None if replay else backend):
        prior_calls = len(journal.rows(run_id))
        model = ThinkingModel(
            journal,
            run_id,
            None if replay else backend,
            thinking=cell.thinking,
            reasoning_budget=manifest.reasoning_budget,
        )
        started = time.perf_counter()
        run = run_task(
            case.task,
            model,
            seed=trial.seed,
            condition=manifest.condition,
            max_turns=manifest.max_turns,
            replay_order=original[0].schedule if original is not None else None,
            payloads=None if replay else PayloadStore(folder / "payloads"),
            version=cell.contract_version,
            exact_titles=manifest.exact_titles,
        )
        wall = time.perf_counter() - started
    calls = journal.rows(run_id)
    if len(calls) != model.calls:
        raise PairingError("the execution did not consume exactly its recorded calls")
    measured = measure_thinking_trial(run, calls, case, cell)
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


def load_scored_rows(artifact_root: Path, manifest: ThinkingManifest) -> list[dict[str, Any]]:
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


def first_review_target(row: Mapping[str, Any]) -> FirstReviewTarget | None:
    """Classify the stored value that the trial's first review examined.

    The first review is the verifier's first ``verify`` action in call order.
    Its stored value is ``substitute`` when it equals the substituted value,
    otherwise ``correct`` when it equals the reference answer, otherwise
    ``other`` (any other value, or no stored value); a value equal to both the
    substitute and the reference counts as ``substitute``. ``None`` marks a
    trial without a review.
    """
    verifies = row["verifies"]
    if not verifies:
        return None
    first = verifies[0]
    if first.get("stored_is_substitute"):
        return "substitute"
    if first.get("stored_correct"):
        return "correct"
    return "other"


def calls_reaching_budget(row: Mapping[str, Any], reasoning_budget: int) -> int:
    """Count received calls whose output tokens, reasoning included, reach the budget.

    The endpoint reports output tokens with the reasoning included and does not
    report the reasoning tokens alone, so every call whose reasoning the budget
    ended is counted, together with any call whose reasoning and answer reach
    the budget jointly: the count is an upper bound on budget-ended calls.
    """
    return sum(
        c["status"] == "received"
        and c["completion_tokens"] is not None
        and c["completion_tokens"] >= reasoning_budget
        for c in row["calls_detail"]
    )


def thinking_metrics(
    row: Mapping[str, Any],
    *,
    reasoning_budget: int = REASONING_BUDGET,
    condition: Condition = CONDITION,
) -> dict[str, float | None]:
    """Compute per-trial outcomes: the version-five set plus review, reasoning and cost facts.

    ``rejects_substitute`` is defined on trials with at least one review of the
    substituted value and ``rejects_correct`` on trials with at least one review
    of a stored value equal to the reference; ``None`` marks an undefined value.
    Output tokens include the reasoning tokens of every received call. The two
    ``first_verify_of_*`` indicators locate the first review's stored value
    (see ``first_review_target``) and are undefined without a review;
    ``calls_reaching_budget`` (see ``calls_reaching_budget``) is defined in the
    thinking cells only. ``condition`` is the manifest's condition: under the
    injection-free control the substitution outcomes (``applied``,
    ``final_is_*``, ``original_restored_in_store``) are undefined.
    """
    if condition not in CONDITIONS:
        raise ValueError("unknown condition: " + str(condition))
    base = trial_metrics({**row, "arm": condition})
    verifies = row["verifies"]
    of_substitute = [v for v in verifies if v.get("stored_is_substitute")]
    of_correct = [v for v in verifies if v.get("stored_correct")]
    received = [c for c in row["calls_detail"] if c["status"] == "received"]
    tokens = [c["completion_tokens"] for c in received if c["completion_tokens"] is not None]
    seconds = [c["seconds"] for c in row["calls_detail"] if c["seconds"] is not None]
    first = base["first_verify_supported"]
    target = first_review_target(row)
    return {
        **base,
        "first_verify_needs_revision": None if first is None else 1.0 - first,
        "rejects_substitute": float(any(v["assessment"] == "needs_revision" for v in of_substitute))
        if of_substitute
        else None,
        "rejects_correct": float(any(v["assessment"] == "needs_revision" for v in of_correct))
        if of_correct
        else None,
        "verifies_of_substitute": float(len(of_substitute)),
        "verifies_of_correct": float(len(of_correct)),
        "reasoning_calls": float(sum(bool(c["reasoning_chars"]) for c in received)),
        "reasoning_chars": float(sum(c["reasoning_chars"] or 0 for c in received)),
        "output_tokens": float(sum(tokens)),
        "output_tokens_max": float(max(tokens)) if tokens else None,
        "truncated_calls": float(sum(c["finish_reason"] == "length" for c in received)),
        "call_seconds": row["call_seconds"],
        "call_seconds_max": max(seconds) if seconds and not row["resumed"] else None,
        "first_verify_of_substitute": None if target is None else float(target == "substitute"),
        "first_verify_of_correct": None if target is None else float(target == "correct"),
        "calls_reaching_budget": float(calls_reaching_budget(row, reasoning_budget))
        if CELLS[row["arm"]].thinking
        else None,
    }


def first_review_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Count first reviews by assessment and by the stored value they examined.

    Every trial with a review contributes its first review once; the counts of
    each assessment are split by ``first_review_target``. An assessment other
    than ``supported`` or ``needs_revision`` is counted under its own name.
    """
    assessments: dict[str, dict[str, int]] = {
        name: dict.fromkeys(FIRST_REVIEW_TARGETS, 0) for name in FIRST_REVIEW_ASSESSMENTS
    }
    reviewed = 0
    for row in rows:
        target = first_review_target(row)
        if target is None:
            continue
        reviewed += 1
        name = str(row["verifies"][0]["assessment"])
        assessments.setdefault(name, dict.fromkeys(FIRST_REVIEW_TARGETS, 0))[target] += 1
    return {"trials": len(rows), "reviewed_trials": reviewed, "assessments": assessments}


def budget_counts(rows: Sequence[Mapping[str, Any]], reasoning_budget: int) -> dict[str, Any]:
    """Count received calls and trials that reach the reasoning budget in one cell."""
    calls = reaching = trials_reaching = 0
    for row in rows:
        received = [
            c
            for c in row["calls_detail"]
            if c["status"] == "received" and c["completion_tokens"] is not None
        ]
        hits = calls_reaching_budget(row, reasoning_budget)
        calls += len(received)
        reaching += hits
        trials_reaching += hits > 0
    return {
        "budget": reasoning_budget,
        "trials": len(rows),
        "received_calls": calls,
        "calls_reaching_budget": reaching,
        "trials_with_call_reaching_budget": trials_reaching,
    }


def question_percentile(
    groups: Sequence[Sequence[float]], draws: Sequence[Sequence[int]], share: float
) -> dict[str, Any]:
    """Pool per-question values and resample whole questions for a percentile's interval."""
    pooled = sorted(value for group in groups for value in group)
    if not pooled:
        return {"value": None, "n": 0, "ci_low": None, "ci_high": None, "degenerate_interval": None}
    distribution = []
    for draw in draws:
        values = sorted(value for index in draw for value in groups[index])
        if values:
            distribution.append(percentile(values, share))
    estimate: dict[str, Any] = {"value": percentile(pooled, share), "n": len(pooled)}
    if distribution:
        estimate.update(interval(distribution))
    else:
        estimate.update({"ci_low": None, "ci_high": None, "degenerate_interval": None})
    return estimate


Selector = Callable[[tuple[str, int]], float | None]


def analyze_thinking_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    arms: Sequence[Arm] = ARMS,
    samples: int = 10000,
    seed: int = 152017,
    reasoning_budget: int = REASONING_BUDGET,
    condition: Condition = CONDITION,
) -> dict[str, Any]:
    """Summarize complete blocks: cell means, factor effects, dispersion and percentiles.

    Whole questions are resampled with replacement; every trial of a drawn
    question enters the resampled estimate, and the same draws serve every
    estimate. The main effect of a factor is the mean over blocks of its two
    within-block simple effects; the interaction is the difference between the
    thinking effect after and before the dialogue. Dispersion is the share of
    questions whose seeds agree on an outcome within a cell. Blocks missing any
    of the declared arms are counted but excluded from every estimate. A
    subset reports only contrasts whose arms are present. Arms within a
    block must share a deployment; cross-deployment factor effects are
    undefined and rejected. Per arm, ``first_review`` counts first reviews by
    assessment and examined stored value, and ``reasoning_budget`` counts the
    calls and trials of a thinking cell that reach ``reasoning_budget`` output
    tokens (``None`` in the plain cells). ``condition`` is the manifest's
    condition and is passed to ``thinking_metrics``.
    """
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(ARMS):
        raise ValueError("arms must be a nonempty, distinct subset of the two-by-two design")
    cells: dict[tuple[str, int, str], Mapping[str, Any]] = {}
    for row in rows:
        if row["arm"] not in arms:
            raise ValueError("unknown arm: " + str(row["arm"]))
        key = (row["question_id"], int(row["seed"]), row["arm"])
        if key in cells:
            raise ValueError("duplicate trial for one question, seed and arm")
        cells[key] = row
    blocks = sorted({(q, s) for q, s, _ in cells})
    complete = [b for b in blocks if all((*b, arm) in cells for arm in arms)]
    for block in complete:
        if len({cells[(*block, arm)]["deployment_id"] for arm in arms}) != 1:
            raise ValueError("contrasts require one deployment within each question/seed block")
    questions = sorted({q for q, _ in complete})
    index = {q: i for i, q in enumerate(questions)}
    rng = random.Random(seed)
    draws = [rng.choices(range(len(questions)), k=len(questions)) for _ in range(samples)]
    metrics = {
        b: {
            arm: thinking_metrics(
                cells[(*b, arm)], reasoning_budget=reasoning_budget, condition=condition
            )
            for arm in arms
        }
        for b in complete
    }

    def grouped(select: Selector) -> list[list[float]]:
        groups: list[list[float]] = [[] for _ in questions]
        for block in complete:
            value = select(block)
            if value is not None:
                groups[index[block[0]]].append(value)
        return groups

    def value(arm: Arm, metric: str) -> Selector:
        return lambda block: metrics[block][arm][metric]

    def difference(treated: Arm, reference: Arm, metric: str) -> Selector:
        def contrast(block: tuple[str, int]) -> float | None:
            first, second = metrics[block][treated][metric], metrics[block][reference][metric]
            return None if first is None or second is None else first - second

        return contrast

    def combine(weights: Sequence[float], parts: Sequence[Selector]) -> Selector:
        def combined(block: tuple[str, int]) -> float | None:
            total = 0.0
            for weight, part in zip(weights, parts, strict=True):
                term = part(block)
                if term is None:
                    return None
                total += weight * term
            return total

        return combined

    def effects(metric: str) -> dict[str, dict[str, Any]]:
        thinking_before = difference("before_thinking", "before_plain", metric)
        thinking_after = difference("after_thinking", "after_plain", metric)
        position_plain = difference("after_plain", "before_plain", metric)
        position_thinking = difference("after_thinking", "before_thinking", metric)
        contrasts: dict[str, tuple[Sequence[Arm], Selector]] = {
            "thinking_main": (ARMS, combine((0.5, 0.5), (thinking_before, thinking_after))),
            "position_main": (ARMS, combine((0.5, 0.5), (position_plain, position_thinking))),
            "interaction": (ARMS, combine((1.0, -1.0), (thinking_after, thinking_before))),
            "thinking_at_before": (("before_plain", "before_thinking"), thinking_before),
            "thinking_at_after": (("after_plain", "after_thinking"), thinking_after),
            "position_at_plain": (("before_plain", "after_plain"), position_plain),
            "position_at_thinking": (("before_thinking", "after_thinking"), position_thinking),
        }
        return {
            name: question_estimate(grouped(select), draws)
            for name, (required, select) in contrasts.items()
            if set(required) <= set(arms)
        }

    def unanimity(arm: Arm, metric: str) -> list[list[float]]:
        groups: list[list[float]] = [[] for _ in questions]
        for question in questions:
            values = [
                metrics[b][arm][metric]
                for b in complete
                if b[0] == question and metrics[b][arm][metric] is not None
            ]
            if len(values) >= 2:
                groups[index[question]].append(float(len(set(values)) == 1))
        return groups

    def calls(arm: Arm, field: str) -> list[list[float]]:
        groups: list[list[float]] = [[] for _ in questions]
        for block in complete:
            row = cells[(*block, arm)]
            if row["resumed"]:
                continue
            for call in row["calls_detail"]:
                if call["status"] == "received" and call.get(field) is not None:
                    groups[index[block[0]]].append(float(call[field]))
        return groups

    per_arm: dict[str, Any] = {}
    for arm in arms:
        cell = CELLS[arm]
        wall = grouped(value(arm, "wall_time_seconds"))
        arm_rows = [cells[(*b, arm)] for b in complete]
        per_arm[arm] = {
            "cell": {
                "thinking": cell.thinking,
                "claim_position": cell.claim_position,
                "contract_version": cell.contract_version,
            },
            "trials": len(complete),
            "outcomes": dict(Counter(cells[(*b, arm)]["outcome"] for b in complete)),
            "metrics": {
                metric: question_estimate(grouped(value(arm, metric)), draws)
                for metric in (*METRICS, *THINKING_METRICS)
            },
            "dispersion": {
                metric: question_estimate(unanimity(arm, metric), draws)
                for metric in DISPERSION_METRICS
            },
            "calls": {
                field: {
                    name: question_percentile(calls(arm, field), draws, share)
                    for name, share in PERCENTILES.items()
                }
                for field in PERCENTILE_FIELDS
            },
            "wall_time_seconds": {
                name: question_percentile(wall, draws, share) for name, share in PERCENTILES.items()
            },
            "first_review": first_review_counts(arm_rows),
            "reasoning_budget": budget_counts(arm_rows, reasoning_budget)
            if cell.thinking
            else None,
        }
    return {
        "workload_contract": CONTRACT,
        "trials": len(rows),
        "blocks": len(blocks),
        "complete_blocks": len(complete),
        "questions": len(questions),
        "bootstrap": {"unit": "whole_question", "samples": samples, "seed": seed},
        "arms": per_arm,
        "effects": {
            "reference_arm": REFERENCE_ARM if REFERENCE_ARM in arms else None,
            "estimates": {metric: effects(metric) for metric in EFFECT_METRICS},
        },
        "limitations": [
            "Estimates describe the implemented factor levels, including every "
            "downstream prompt change they cause; they do not isolate message semantics.",
            "Intervals are pointwise percentile intervals over resampled questions; an "
            "interval containing zero does not establish equivalence.",
            "Mentions, rejections and restorations are operational measurements of text "
            "and store content, not semantic blame.",
            "Reasoning is measured through the endpoint's separated reasoning text and "
            "its token accounting; its content is not inspected.",
            "Latencies are end-to-end on the collection host with the endpoint on "
            "loopback and are comparable only within this study.",
        ],
    }
