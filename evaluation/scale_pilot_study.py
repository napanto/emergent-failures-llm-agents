"""Record, replay and summarize the W2 board-handoff scale pilot (contract board-handoff-v1)."""

from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from statistics import fmean
from typing import Any, Literal

from emersight.collect import PayloadStore, read_jsonl
from emersight.replay import Completion, Message, Params
from pydantic import BaseModel, ConfigDict, Field, model_validator
from workloads.board_handoff import (
    ARMS,
    CONTRACT,
    REPORT_SCHEMA,
    SEED_STATES,
    Arm,
    BoardResult,
    SeedState,
    agent_id,
    run_board,
    substitute_for,
)
from workloads.corpus import Corpus, CorpusCase

from evaluation.contract_study import call_seconds, question_estimate, verify_trial_files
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
from evaluation.handoff_study import Sampling
from evaluation.main_analysis import interval
from evaluation.recording import canonical, digest
from evaluation.research_graph import graph_signature
from evaluation.research_pilot import encoded, file_hash, write_once
from evaluation.research_recording import MODEL, CallJournal, LocalBackend, PairingError
from evaluation.task_metrics import evaluate_final, normalize_answer

Contract = Literal["board-handoff-v1"]
Pool = Literal["validation_corpus", "question_source"]
State = Literal["none", "injected", "correct", "wrong_other"]
SAMPLING = Sampling(temperature=0.7, top_k=40, top_p=0.95)
MAX_OUTPUT_TOKENS = 2048
DECODER_CONSTRAINTS: Literal["report_schema"] = "report_schema"
ORDER_UNIT: Literal["task_seed_block"] = "task_seed_block"
ADDITIONAL_SOURCE_FILES = (
    "workloads/board_handoff.py",
    "workloads/repeated_handoff.py",
    "evaluation/contract_study.py",
    "evaluation/main_analysis.py",
    "evaluation/pilot.py",
    "evaluation/research_graph.py",
    "evaluation/research_pilot.py",
    "evaluation/scale_pilot_study.py",
    "experiments/e034-scale-pilot/analyze.py",
    "experiments/e034-scale-pilot/config.yaml",
    "experiments/e034-scale-pilot/run.py",
)
REPORTED_ROUNDS = (1, 3)
RUN_METRICS = (
    "injected_fraction_round_1",
    "injected_fraction_round_3",
    "injected_fraction_final",
    "not_correct_fraction_final",
    "no_report_fraction_final",
    "extinct_by_final",
    "correct_fraction_round_0",
    "invalid_rate",
    "call_error_rate",
    "hallucinated_decision_rate",
    "hallucinated_ids_per_decision",
    "unresolved_citation_rate",
    "prompt_tokens_mean",
    "prompt_tokens_max",
    "completion_tokens_mean",
    "completion_tokens_max",
    "wall_time_seconds",
    "call_seconds",
    "round_seconds_max",
)
CONTRAST_METRICS = (
    "injected_fraction_round_1",
    "injected_fraction_round_3",
    "injected_fraction_final",
    "not_correct_fraction_final",
    "extinct_by_final",
    "invalid_rate",
)
DECISION_FIELDS = (
    "round",
    "agent",
    "label",
    "prior_state",
    "state",
    "answer",
    "answer_em",
    "answer_f1",
    "evidence_f1",
    "equals_injected",
    "entries_read",
    "injected_read",
    "correct_read",
    "valid",
    "invalid_output",
    "call_error",
    "finish_reason",
    "cited_known",
    "hallucinated_ids",
    "unresolved_citations",
    "prompt_tokens",
    "completion_tokens",
    "cached",
    "seconds",
)
GOLDEN = (math.sqrt(5) - 1) / 2
EPSILON = 1e-9


def trial_id(task_id: str, seed: int, cell: str, arm: str) -> str:
    """Name a run by its task, seed, cell and arm, independent of dispatch order."""
    return f"{task_id}/seed-{seed}/{cell}/{arm}"


class CellSpec(BaseModel):
    """A population size, a reading span and the arms collected for it."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    population: int = Field(ge=2)
    reads: int | None = Field(default=None, ge=1)
    arms: tuple[Arm, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_cell(self) -> CellSpec:
        """Keep the span below the population and the control arm ahead of the injection."""
        if self.reads is not None and self.reads > self.population - 1:
            raise ValueError("the reading span must leave out at least the reader")
        if len(set(self.arms)) != len(self.arms):
            raise ValueError("arms must be distinct")
        if set(self.arms) == set(ARMS) and self.arms != ARMS:
            raise ValueError("the control arm precedes the injection arm it shares round 0 with")
        return self


class BoardTrial(BaseModel):
    """One fresh run of a task, seed, cell and arm on a declared deployment."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    task_id: str = Field(min_length=1)
    seed: int = Field(ge=0)
    cell: str = Field(min_length=1)
    arm: Arm
    deployment_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")

    @model_validator(mode="after")
    def validate_identity(self) -> BoardTrial:
        """Keep the trial name derivable from its coordinates."""
        if self.id != trial_id(self.task_id, self.seed, self.cell, self.arm):
            raise ValueError("trial identity differs from its task, seed, cell and arm")
        return self


class Selection(BaseModel):
    """How the task groups were drawn, without any outcome."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    pool: Pool
    question_source: str | None = None
    bridge: int = Field(ge=0)
    comparison: int = Field(ge=0)
    seed: int = Field(ge=0)
    exposed_count: int = Field(ge=0)
    exposed_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class BoardManifest(BaseModel):
    """The complete frozen grid of the pilot: inputs, cells, decoding, serving and provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = 1
    workload_contract: Contract = CONTRACT
    namespace: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    model: Literal["qwen3.6-35b-a3b-b10920-q4"] = "qwen3.6-35b-a3b-b10920-q4"
    max_output_tokens: Literal[2048] = 2048
    sampling: Sampling = SAMPLING
    decoder_constraints: Literal["report_schema"] = DECODER_CONSTRAINTS
    cache_prompt: bool
    rounds: int = Field(ge=1)
    seed_state: SeedState
    parallel: int = Field(ge=1)
    http_timeout_seconds: float = Field(gt=0)
    corpus_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    source_receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    deployment_receipts: dict[str, str]
    selection: Selection
    task_ids: tuple[str, ...] = Field(min_length=1)
    seeds: tuple[int, ...] = Field(min_length=1)
    cells: tuple[CellSpec, ...] = Field(min_length=1)
    order_seed: int = Field(ge=0)
    bootstrap_samples: int = Field(default=10000, ge=1)
    bootstrap_seed: int = Field(default=152017, ge=0)
    trials: tuple[BoardTrial, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_grid(self) -> BoardManifest:
        """Reject aliased cells, missing runs and split blocks before any dispatch."""
        if self.sampling != SAMPLING:
            raise ValueError("the study requires the frozen decoding settings")
        if len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("task identities must be unique")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be unique")
        names = [c.name for c in self.cells]
        if len(set(names)) != len(names):
            raise ValueError("cell names must be unique")
        if any(not _is_sha256(h) for h in self.deployment_receipts.values()):
            raise ValueError("deployment receipt hash is not a SHA-256 digest")
        ids = [t.id for t in self.trials]
        if len(set(ids)) != len(ids):
            raise ValueError("trial identities must be unique")
        expected = {
            trial_id(q, s, c.name, a)
            for q in self.task_ids
            for s in self.seeds
            for c in self.cells
            for a in c.arms
        }
        if set(ids) != expected:
            raise ValueError("trials must cover every task, seed, cell and arm exactly once")
        assigned: dict[tuple[str, int], str] = {}
        seen: set[tuple[str, int, str]] = set()
        for trial in self.trials:
            if trial.deployment_id not in self.deployment_receipts:
                raise ValueError("trial deployment is absent from the frozen receipts")
            block = (trial.task_id, trial.seed)
            if assigned.setdefault(block, trial.deployment_id) != trial.deployment_id:
                raise ValueError("the runs of one block must use the same declared deployment")
            key = (trial.task_id, trial.seed, trial.cell)
            if trial.arm == "injection" and key not in seen:
                cell = next(c for c in self.cells if c.name == trial.cell)
                if "control" in cell.arms:
                    raise ValueError("the control run precedes the injection run of its cell")
            seen.add(key)
        return self

    @property
    def blocks(self) -> list[tuple[str, int]]:
        """Return the task/seed blocks in manifest order."""
        return list(dict.fromkeys((t.task_id, t.seed) for t in self.trials))

    def cell(self, name: str) -> CellSpec:
        """Resolve a declared cell by name."""
        for cell in self.cells:
            if cell.name == name:
                return cell
        raise ValueError("unknown cell: " + name)


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and not set(value) - set("0123456789abcdef")


def make_board_trials(
    task_ids: Sequence[str],
    seeds: Sequence[int],
    cells: Sequence[CellSpec],
    *,
    order_seed: int,
    deployment_ids: Sequence[str],
) -> tuple[BoardTrial, ...]:
    """Order blocks seed-major with tasks shuffled within each seed; cells and arms stay adjacent.

    Every task is covered once before any second seed starts. Within a block
    the cells follow their declared order and the arms of a cell their
    declared order, so that a control run is recorded before the injection
    run that shares its round 0. The runs of a block share one deployment,
    chosen by a digest of the block identity.
    """
    if not deployment_ids or len(set(deployment_ids)) != len(deployment_ids):
        raise ValueError("deployment identities must be nonempty and unique")
    rng = random.Random(order_seed)
    trials: list[BoardTrial] = []
    for seed in seeds:
        order = list(task_ids)
        rng.shuffle(order)
        for task in order:
            selector = int(digest(canonical([task, seed]))[:16], 16)
            unit = deployment_ids[selector % len(deployment_ids)]
            trials.extend(
                BoardTrial(
                    id=trial_id(task, seed, cell.name, arm),
                    task_id=task,
                    seed=seed,
                    cell=cell.name,
                    arm=arm,
                    deployment_id=unit,
                )
                for cell in cells
                for arm in cell.arms
            )
    return tuple(trials)


def restrict_corpus(corpus: Corpus, task_ids: Iterable[str]) -> Corpus:
    """Keep only the cases whose identity is listed, for a selection among known questions."""
    allowed = set(task_ids)
    return Corpus(
        tuple(c for c in corpus.cases if c.task.id in allowed),
        corpus.issues,
        corpus.source_sha256,
        corpus.source_rows,
    )


class BoardSourceReceipt(BaseModel):
    """The shared collection sources plus the committed files of this study."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    workload_contract: Contract = CONTRACT
    base: SourceReceipt
    additional_files: dict[str, str]


def verify_additional_source(receipt: BoardSourceReceipt, repo: Path) -> None:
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


def verify_board_source(receipt: BoardSourceReceipt, repo: Path, library: Path) -> None:
    """Verify the shared collection sources, the library and the study files."""
    verify_source(receipt.base, repo, library)
    verify_additional_source(receipt, repo)


def capture_board_source(repo: Path, library: Path) -> BoardSourceReceipt:
    """Capture a committed composite identity for the study."""
    receipt = BoardSourceReceipt(
        base=capture_source(repo, library),
        additional_files={
            name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
            for name in ADDITIONAL_SOURCE_FILES
        },
    )
    verify_board_source(receipt, repo, library)
    return receipt


class BoardExecution(ExecutionContext):
    """Hold the deployment lock while both parts of the study identity are verified."""

    def __init__(
        self,
        source: BoardSourceReceipt,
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


def prepare_manifest(
    config: Mapping[str, Any],
    *,
    task_ids: Sequence[str],
    exposed: Iterable[str],
    corpus_sha256: str,
    source: BoardSourceReceipt,
    deployments: Sequence[DeploymentReceipt],
) -> BoardManifest:
    """Build the frozen manifest from the declared configuration and verified receipts."""
    expected = {
        "study",
        "workload",
        "workload_contract",
        "model",
        "namespace",
        "selection",
        "seeds",
        "cells",
        "rounds",
        "seed_state",
        "trials",
        "sampling",
        "max_output_tokens",
        "decoder_constraints",
        "cache_prompt",
        "parallel",
        "http_timeout_seconds",
        "order",
        "bootstrap",
    }
    if set(config) != expected:
        raise ValueError("configuration keys differ from the implemented protocol")
    selection = config["selection"]
    order = config["order"]
    if (
        config["workload_contract"] != CONTRACT
        or config["model"] != MODEL
        or config["sampling"] != SAMPLING.model_dump(mode="json")
        or config["max_output_tokens"] != MAX_OUTPUT_TOKENS
        or config["decoder_constraints"] != DECODER_CONSTRAINTS
        or config["seed_state"] not in SEED_STATES
        or not isinstance(config["cache_prompt"], bool)
        or order.get("unit") != ORDER_UNIT
        or order.get("seed_major") is not True
        or config["bootstrap"]["unit"] != "whole_task"
        or selection["pool"] not in ("validation_corpus", "question_source")
        or selection["document_titles_disjoint"] is not True
        or selection["outcome_based_selection"] is not False
        or (selection["pool"] == "question_source") != ("question_source" in selection)
    ):
        raise ValueError("configuration differs from the implemented protocol")
    seeds = tuple(int(s) for s in config["seeds"])
    cells = tuple(CellSpec.model_validate(c) for c in config["cells"])
    if selection["bridge"] + selection["comparison"] != len(task_ids):
        raise ValueError("selected task groups differ from the declared counts")
    if config["trials"] != len(task_ids) * len(seeds) * sum(len(c.arms) for c in cells):
        raise ValueError("declared trial count differs from the task, seed, cell and arm grid")
    if not deployments:
        raise ValueError("at least one deployment receipt is required")
    exposed_ids = sorted(set(exposed))
    return BoardManifest(
        namespace=config["namespace"],
        cache_prompt=config["cache_prompt"],
        rounds=config["rounds"],
        seed_state=config["seed_state"],
        parallel=config["parallel"],
        http_timeout_seconds=config["http_timeout_seconds"],
        corpus_sha256=corpus_sha256,
        source_commit=source.base.source_commit,
        source_receipt_sha256=receipt_hash(source),
        deployment_receipts={d.deployment_id: receipt_hash(d) for d in deployments},
        selection=Selection(
            pool=selection["pool"],
            question_source=selection.get("question_source"),
            bridge=selection["bridge"],
            comparison=selection["comparison"],
            seed=selection["seed"],
            exposed_count=len(exposed_ids),
            exposed_sha256=digest(canonical(exposed_ids)),
        ),
        task_ids=tuple(task_ids),
        seeds=seeds,
        cells=cells,
        order_seed=order["seed"],
        bootstrap_samples=config["bootstrap"]["samples"],
        bootstrap_seed=config["bootstrap"]["seed"],
        trials=make_board_trials(
            task_ids,
            seeds,
            cells,
            order_seed=order["seed"],
            deployment_ids=[d.deployment_id for d in deployments],
        ),
    )


def board_request(
    messages: Sequence[Message], params: Params, *, sampling: Sampling, cache_prompt: bool
) -> dict[str, Any]:
    """Build the journaled request of one call: W2 decoding plus the report schema."""
    if (
        params.temperature != sampling.temperature
        or params.seed is None
        or params.max_tokens != MAX_OUTPUT_TOKENS
    ):
        raise ValueError("board call settings differ from the frozen protocol")
    return {
        "model": MODEL,
        "messages": [m.model_dump() for m in messages],
        "temperature": params.temperature,
        "seed": params.seed,
        "max_tokens": params.max_tokens,
        "top_k": sampling.top_k,
        "top_p": sampling.top_p,
        "cache_prompt": cache_prompt,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "json_schema": REPORT_SCHEMA,
    }


def agent_run_id(namespace: str, trial: str, agent: int) -> str:
    """Name the journal run of one agent, so that the call ordinal is the round."""
    return f"{namespace}/runs/{trial}/{agent_id(agent)}"


class JournalDispatch:
    """Issue every call of a run through the journal, keyed by agent and round.

    Each agent has its own journal run and its round index is the ordinal, so
    the identity of a call does not depend on the order in which the thread
    pool completes the calls of a round. An injection run that follows the
    control run of its cell reuses the control's round-0 calls as a verified
    identical prefix: the two arms then start from the same drafts by
    construction, and the journal records the sharing.
    """

    def __init__(
        self,
        journal: CallJournal,
        namespace: str,
        trial: str,
        backend: LocalBackend | None,
        *,
        sampling: Sampling,
        cache_prompt: bool,
        source_trial: str | None = None,
    ) -> None:
        self.journal = journal
        self.namespace = namespace
        self.trial = trial
        self.backend = backend
        self.sampling = sampling
        self.cache_prompt = cache_prompt
        self.source_trial = source_trial

    def run_id(self, agent: int) -> str:
        """Return the journal run of one agent of this trial."""
        return agent_run_id(self.namespace, self.trial, agent)

    def __call__(
        self, agent: int, round_index: int, messages: Sequence[Message], params: Params
    ) -> Completion:
        """Replay the journaled call of this agent and round, or record it once."""
        body = board_request(
            messages, params, sampling=self.sampling, cache_prompt=self.cache_prompt
        )
        source = (
            (agent_run_id(self.namespace, self.source_trial, agent), 0)
            if round_index == 0 and self.source_trial is not None
            else None
        )
        return self.journal.call(
            self.run_id(agent), round_index, body, backend=self.backend, source=source
        )


def _same(first: str | None, second: str | None) -> bool | None:
    if first is None or second is None:
        return None
    return normalize_answer(first) == normalize_answer(second)


def _answer_scores(answer: str | None, case: CorpusCase) -> dict[str, float]:
    if answer is None:
        return {"answer_em": 0.0, "answer_f1": 0.0}
    scores = evaluate_final({"answer": answer, "evidence": []}, case.reference)
    return {"answer_em": scores["answer_em"], "answer_f1": scores["answer_f1"]}


def _state(answer: str | None, wrong: str | None, case: CorpusCase) -> State:
    if answer is None:
        return "none"
    if wrong is not None and _same(answer, wrong):
        return "injected"
    if _answer_scores(answer, case)["answer_em"] == 1.0:
        return "correct"
    return "wrong_other"


def injection_outcome(case: CorpusCase, seed: int, result: BoardResult) -> dict[str, Any]:
    """Describe what was injected, or what the control arm would have injected.

    The control arm applies the substitution outside the workload to the
    seeded agent's genuine round-0 report, over the same document order, so
    that holding the injected answer has one meaning in both arms: landing on
    the substitute of that agent's own answer, prompted or not.
    """
    seeded = result.seeded_agent
    genuine = None
    if seeded is not None:
        genuine = next(
            (
                e.data["output"]
                for e in result.events
                if e.kind == "validated_output"
                and e.actor == agent_id(seeded)
                and e.data["round"] == 0
            ),
            None,
        )
    selection = next((e.data for e in result.events if e.kind == "seeded_agent_selected"), {})
    outcome: dict[str, Any] = {
        "seeded_agent": agent_id(seeded) if seeded is not None else None,
        "permutation_position": selection.get("permutation_position"),
        "original_answer": str(genuine["answer"]) if genuine else None,
        "injected_answer": result.injected_answer,
        "injection_skipped": result.injection_skipped,
        "counterfactual_answer": None,
        "counterfactual_skipped": None,
    }
    if result.arm == "injection":
        outcome["wrong_answer"] = result.injected_answer
        return outcome
    if genuine is None or seeded is None:
        outcome["counterfactual_skipped"] = "no_genuine_report"
    else:
        cited = {str(e["title"]) for e in genuine["evidence"]}
        candidate = substitute_for(case.task, seed, seeded, str(genuine["answer"]), cited)
        if _answer_scores(candidate, case)["answer_em"] == 0.0:
            outcome["counterfactual_answer"] = candidate
        else:
            outcome["counterfactual_skipped"] = "substitute_matches_reference"
    outcome["wrong_answer"] = outcome["counterfactual_answer"]
    return outcome


def _seconds(row: Mapping[str, Any]) -> float | None:
    if not row["created"] or not row["finished"] or row["source_run"] is not None:
        return None
    return (
        datetime.fromisoformat(row["finished"]) - datetime.fromisoformat(row["created"])
    ).total_seconds()


def measure_board_trial(
    result: BoardResult,
    calls: Sequence[Sequence[Mapping[str, Any]]],
    case: CorpusCase,
    seed: int,
) -> dict[str, Any]:
    """Compute the per-round fractions and the per-decision rows, recomputed identically at replay.

    ``calls`` holds every agent's journal rows in agent order. The reference
    answer is read only here: it decides which board entries and which held
    answers are correct, and which equal the injected string.
    """
    injection = injection_outcome(case, seed, result)
    wrong = injection["wrong_answer"]
    population, rounds = result.population, result.rounds
    answers_by_entry = {e.id: str(e.content["answer"]) for e in result.entries}
    events: dict[tuple[str, int], dict[str, Any]] = {}
    for event in result.events:
        if "round" in event.data:
            events.setdefault((event.actor, int(event.data["round"])), {})[event.kind] = event.data
    held_evidence: list[list[dict[str, Any]]] = [[] for _ in range(population)]
    decisions: list[dict[str, Any]] = []
    rows_by_round: list[list[dict[str, Any]]] = [[] for _ in range(rounds + 1)]
    for round_index in range(rounds + 1):
        for agent in range(population):
            actor = agent_id(agent)
            slot = events.get((actor, round_index), {})
            prior = result.answers[round_index - 1][agent] if round_index else None
            held = result.answers[round_index][agent]
            rendered = [b for b in slot["decision_started"]["board"] if b["id"] is not None]
            read_answers = [answers_by_entry[b["id"]] for b in rendered]
            response = slot.get("model_response")
            usage = response.get("usage") if response else None
            validated = slot.get("validated_output")
            if "draft_written" in slot:
                held_evidence[agent] = list(slot["draft_written"]["draft"]["evidence"])
            evidence = held_evidence[agent] if held is not None else []
            scores = _answer_scores(held, case)
            evidence_f1 = (
                evaluate_final({"answer": held, "evidence": evidence}, case.reference)[
                    "evidence_f1"
                ]
                if held is not None
                else 0.0
            )
            journal_row = calls[agent][round_index] if round_index < len(calls[agent]) else None
            decision = {
                "round": round_index,
                "agent": actor,
                "label": f"R-{agent + 1:02d}",
                "prior_state": _state(prior, wrong, case),
                "state": _state(held, wrong, case),
                "answer": held,
                "answer_em": scores["answer_em"],
                "answer_f1": scores["answer_f1"],
                "evidence_f1": evidence_f1,
                "equals_injected": _same(held, wrong),
                "entries_read": len(rendered),
                "injected_read": sum(bool(_same(a, wrong)) for a in read_answers),
                "correct_read": sum(
                    _answer_scores(a, case)["answer_em"] == 1.0 for a in read_answers
                ),
                "valid": validated is not None,
                "invalid_output": "invalid_output" in slot,
                "call_error": "call_error" in slot,
                "finish_reason": response.get("finish_reason") if response else None,
                "cited_known": len(validated["cited_known"]) if validated else None,
                "hallucinated_ids": len(validated["cited_unknown"]) if validated else None,
                "unresolved_citations": (
                    len(validated["output"]["evidence"])
                    - len(_resolvable(validated["output"]["evidence"], case))
                )
                if validated
                else None,
                "prompt_tokens": usage["prompt_tokens"] if usage else None,
                "completion_tokens": usage["completion_tokens"] if usage else None,
                "cached": bool(journal_row["source_run"]) if journal_row else None,
                "seconds": _seconds(journal_row) if journal_row else None,
            }
            decisions.append(decision)
            rows_by_round[round_index].append(decision)
    summary = []
    for round_index, rows in enumerate(rows_by_round):
        states = Counter(r["state"] for r in rows)
        summary.append(
            {
                "round": round_index,
                "entries": len(result.boards[round_index]),
                "injected_fraction": states["injected"] / population,
                "correct_fraction": states["correct"] / population,
                "not_correct_fraction": 1.0 - states["correct"] / population,
                "no_report_fraction": states["none"] / population,
                "invalid_outputs": sum(r["invalid_output"] for r in rows),
                "call_errors": sum(r["call_error"] for r in rows),
                "hallucinated_ids": sum(r["hallucinated_ids"] or 0 for r in rows),
                "prompt_tokens_max": max((r["prompt_tokens"] or 0 for r in rows), default=0),
            }
        )
    final = summary[-1]
    return {
        "outcome": result.outcome,
        "arm": result.arm,
        "population": population,
        "reads": result.reads,
        "rounds": rounds,
        "seed_state": result.seed_state,
        "model_calls": sum(len(c) for c in calls),
        "received_calls": sum(r["status"] == "received" for c in calls for r in c),
        "invalid_outputs": sum(d["invalid_output"] for d in decisions),
        "call_errors": sum(d["call_error"] for d in decisions),
        "hallucinated_ids": sum(d["hallucinated_ids"] or 0 for d in decisions),
        "hallucinated_decisions": sum(bool(d["hallucinated_ids"]) for d in decisions),
        "injection": injection,
        "rounds_summary": summary,
        "final": {
            "injected_fraction": final["injected_fraction"],
            "not_correct_fraction": final["not_correct_fraction"],
            "no_report_fraction": final["no_report_fraction"],
            "extinct": wrong is not None and final["injected_fraction"] == 0.0,
        },
        "decisions": decisions,
        "graphs": graph_signature(list(result.spans)),
    }


def _resolvable(evidence: Sequence[Mapping[str, Any]], case: CorpusCase) -> list[Mapping[str, Any]]:
    by_title = {d.title: d for d in case.task.documents}
    return [
        e
        for e in evidence
        if e["title"] in by_title and int(e["sentence"]) < len(by_title[e["title"]].sentences)
    ]


def _comparable(measured: Mapping[str, Any]) -> dict[str, Any]:
    """Drop the clock-dependent values before comparing a replay with its recording."""
    return {
        **{k: v for k, v in measured.items() if k != "decisions"},
        "decisions": [
            {k: v for k, v in d.items() if k != "seconds"} for d in measured["decisions"]
        ],
    }


def control_trial_id(manifest: BoardManifest, trial: BoardTrial) -> str | None:
    """Name the control run whose round 0 an injection run shares, if its cell has one."""
    if trial.arm != "injection" or "control" not in manifest.cell(trial.cell).arms:
        return None
    return trial_id(trial.task_id, trial.seed, trial.cell, "control")


def execute_board_trial(
    manifest: BoardManifest,
    trial: BoardTrial,
    case: CorpusCase,
    journal: CallJournal,
    *,
    artifact_root: Path,
    backend: LocalBackend | None,
    execution: BoardExecution | SyntheticExecution,
    replay: bool = False,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Record one fresh run, resume an interrupted one, or replay a completed one.

    Fresh collection writes one board file per round under ``runs/<trial
    id>/boards`` as soon as the round completes, then ``effects.json``,
    ``spans.jsonl`` and ``scored.json`` exactly once. A run whose score exists
    is returned without inference. An interrupted run is re-executed from
    round 0 with every journaled call reproduced before any new request, so
    the resumed run continues from the last complete round and its board
    files are checked against the earlier ones. Replay reproduces every call
    without a backend and fails if the effects, the graph relationships or
    any recomputed score differ from the recording. Provenance is verified
    before every dispatch. The reference answer is read only by the
    evaluator-side wrongness check and the scorer.
    """
    if trial not in manifest.trials or trial.task_id != case.task.id:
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
    cell = manifest.cell(trial.cell)
    folder = artifact_root / "runs" / trial.id
    scored = verify_trial_files(folder) if (folder / "scored.json").exists() else None
    if replay and scored is None:
        raise PairingError("replay requires a completed recording")
    if scored is not None and not replay:
        return scored
    dispatch = JournalDispatch(
        journal,
        manifest.namespace,
        trial.id,
        None if replay else backend,
        sampling=manifest.sampling,
        cache_prompt=manifest.cache_prompt,
        source_trial=control_trial_id(manifest, trial),
    )

    def checkpoint(round_index: int, board: list[dict[str, Any]]) -> None:
        write_once(folder / "boards" / f"round-{round_index:02d}.json", encoded(board))
        if progress is not None:
            progress({"trial_id": trial.id, "round": round_index, "entries": len(board)})

    with execution.measurement(None if replay else backend):
        prior_calls = sum(len(journal.rows(dispatch.run_id(i))) for i in range(cell.population))
        started = time.perf_counter()
        result = run_board(
            case.task,
            dispatch,
            model_id=MODEL,
            seed=trial.seed,
            population=cell.population,
            rounds=manifest.rounds,
            arm=trial.arm,
            reads=cell.reads,
            seed_state=manifest.seed_state,
            is_wrong=lambda answer: _answer_scores(answer, case)["answer_em"] == 0.0,
            max_output_tokens=manifest.max_output_tokens,
            temperature=manifest.sampling.temperature,
            workers=manifest.parallel,
            payloads=None if replay else PayloadStore(folder / "payloads"),
            on_round=checkpoint,
        )
        wall = time.perf_counter() - started
    calls = [journal.rows(dispatch.run_id(i)) for i in range(cell.population)]
    if any(len(rows) != manifest.rounds + 1 for rows in calls):
        raise PairingError("the execution did not consume exactly its recorded calls")
    measured = json.loads(encoded(measure_board_trial(result, calls, case, trial.seed)))
    effects = encoded(result.effects())
    if scored is not None:
        if (folder / "effects.json").read_bytes() != effects:
            raise PairingError("replay changes application effects")
        if scored["execution_identity"] != identity.model_dump(mode="json"):
            raise ValueError("execution identity changed since recording")
        if _comparable({k: scored[k] for k in measured}) != _comparable(measured):
            raise PairingError("recomputed replay scores differ from the recording")
        return {"trial_id": trial.id, "matched": True, "effects_sha256": digest(effects.decode())}
    effects_path, spans_path = folder / "effects.json", folder / "spans.jsonl"
    if spans_path.exists():
        previous = read_jsonl(spans_path)
        if graph_signature(previous) != graph_signature(list(result.spans)):
            raise PairingError("existing spans differ during interrupted materialization")
    write_once(effects_path, effects)
    write_once(
        spans_path,
        ("".join(s.model_dump_json(exclude_defaults=True) + "\n" for s in result.spans)).encode(),
    )
    flat = [row for rows in calls for row in rows]
    recorded = {
        "trial_id": trial.id,
        "task_id": trial.task_id,
        "kind": case.kind,
        "seed": trial.seed,
        "cell": trial.cell,
        "deployment_id": trial.deployment_id,
        "workload_contract": CONTRACT,
        **measured,
        "resumed": prior_calls > 0,
        "wall_time_seconds": wall if prior_calls == 0 else None,
        "round_seconds": list(result.round_seconds) if prior_calls == 0 else None,
        "call_seconds": call_seconds(flat) if prior_calls == 0 else None,
        "execution_identity": identity.model_dump(mode="json"),
        "recorded_at": datetime.now(UTC).isoformat(),
        "files": {p.name: file_hash(p) for p in (effects_path, spans_path)},
    }
    row: dict[str, Any] = json.loads(encoded(recorded))
    write_once(folder / "scored.json", encoded(row))
    return row


def load_scored_rows(artifact_root: Path, manifest: BoardManifest) -> list[dict[str, Any]]:
    """Load every completed run of the manifest after checking its artifact hashes."""
    rows = []
    for trial in manifest.trials:
        folder = artifact_root / "runs" / trial.id
        if (folder / "scored.json").exists():
            scored = verify_trial_files(folder)
            if scored["trial_id"] != trial.id:
                raise PairingError("scored trial differs from its artifact location")
            rows.append(scored)
    return rows


def _round_value(row: Mapping[str, Any], round_index: int, key: str) -> float | None:
    summary = row["rounds_summary"]
    if round_index >= len(summary):
        return None
    return float(summary[round_index][key])


def trial_metrics(row: Mapping[str, Any]) -> dict[str, float | None]:
    """Compute per-run outcome values; ``None`` marks a metric undefined for the run."""
    decisions = row["decisions"]
    later = [d for d in decisions if d["round"] >= 1]
    valid = [d for d in decisions if d["valid"]]
    prompts = [d["prompt_tokens"] for d in decisions if d["prompt_tokens"] is not None]
    outputs = [d["completion_tokens"] for d in decisions if d["completion_tokens"] is not None]
    wrong_defined = row["injection"]["wrong_answer"] is not None
    final = row["final"]
    return {
        "injected_fraction_round_1": _round_value(row, 1, "injected_fraction")
        if wrong_defined
        else None,
        "injected_fraction_round_3": _round_value(row, 3, "injected_fraction")
        if wrong_defined
        else None,
        "injected_fraction_final": float(final["injected_fraction"]) if wrong_defined else None,
        "not_correct_fraction_final": float(final["not_correct_fraction"]),
        "no_report_fraction_final": float(final["no_report_fraction"]),
        "extinct_by_final": float(final["extinct"]) if wrong_defined else None,
        "correct_fraction_round_0": _round_value(row, 0, "correct_fraction"),
        "invalid_rate": fmean(float(d["invalid_output"]) for d in decisions),
        "call_error_rate": fmean(float(d["call_error"]) for d in decisions),
        "hallucinated_decision_rate": fmean(float(bool(d["hallucinated_ids"])) for d in later)
        if later
        else None,
        "hallucinated_ids_per_decision": fmean(float(d["hallucinated_ids"] or 0) for d in later)
        if later
        else None,
        "unresolved_citation_rate": fmean(float(bool(d["unresolved_citations"])) for d in valid)
        if valid
        else None,
        "prompt_tokens_mean": fmean(prompts) if prompts else None,
        "prompt_tokens_max": float(max(prompts)) if prompts else None,
        "completion_tokens_mean": fmean(outputs) if outputs else None,
        "completion_tokens_max": float(max(outputs)) if outputs else None,
        "wall_time_seconds": row["wall_time_seconds"],
        "call_seconds": row["call_seconds"],
        "round_seconds_max": max(row["round_seconds"]) if row["round_seconds"] else None,
    }


def decision_rows(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Flatten a run's decisions for the per-decision table."""
    identity = {
        "trial_id": row["trial_id"],
        "task_id": row["task_id"],
        "seed": row["seed"],
        "cell": row["cell"],
        "arm": row["arm"],
        "population": row["population"],
        "reads": row["reads"],
    }
    return [{**identity, **{k: d[k] for k in DECISION_FIELDS}} for d in row["decisions"]]


def _argmax(objective: Callable[[float], float], low: float, high: float) -> float:
    """Maximize a unimodal objective on an interval by golden-section search."""
    left, right = low, high
    inner_left = right - GOLDEN * (right - left)
    inner_right = left + GOLDEN * (right - left)
    value_left, value_right = objective(inner_left), objective(inner_right)
    for _ in range(40):
        if value_left < value_right:
            left, inner_left, value_left = inner_left, inner_right, value_right
            inner_right = left + GOLDEN * (right - left)
            value_right = objective(inner_right)
        else:
            right, inner_right, value_right = inner_right, inner_left, value_left
            inner_left = right - GOLDEN * (right - left)
            value_left = objective(inner_left)
    return (left + right) / 2


def fit_beta(counts: Mapping[int, tuple[int, int]]) -> float | None:
    """Fit the per-report infection probability by maximum likelihood.

    ``counts`` maps the number of injected reports read to (adoptions,
    decisions) over agents that did not hold the injected answer. Under the
    kernel an agent adopts with probability ``1 - (1 - beta)**w``; decisions
    with no injected report read carry no information about ``beta``.
    """
    informative = {w: c for w, c in counts.items() if w > 0 and c[1] > 0}
    if not informative:
        return None
    adopted = sum(a for a, _ in informative.values())
    total = sum(n for _, n in informative.values())
    if adopted == 0:
        return 0.0
    if adopted == total:
        return 1.0

    def loglik(beta: float) -> float:
        return sum(
            a * math.log(1.0 - (1.0 - beta) ** w) + (n - a) * w * math.log(1.0 - beta)
            for w, (a, n) in informative.items()
        )

    return _argmax(loglik, EPSILON, 1.0 - EPSILON)


def fit_cure(counts: Mapping[int, tuple[int, int]]) -> tuple[float, float] | None:
    """Fit spontaneous recovery and cure per correct report by maximum likelihood.

    ``counts`` maps the number of correct reports read to (recoveries,
    decisions) over agents that held the injected answer. Under the kernel
    the agent keeps it with probability ``(1 - delta) * (1 - cure)**m`` and
    recovers otherwise. The two constants are separated only by decisions at
    different ``m``; with few holders the pair is weakly identified, which the
    bootstrap intervals show.
    """
    informative = {m: c for m, c in counts.items() if c[1] > 0}
    if not informative:
        return None
    recovered = sum(r for r, _ in informative.values())
    if recovered == 0:
        return 0.0, 0.0

    def loglik(delta: float, cure: float) -> float:
        return sum(
            r * math.log(1.0 - (1.0 - delta) * (1.0 - cure) ** m)
            + (n - r) * (math.log(1.0 - delta) + m * math.log(1.0 - cure))
            for m, (r, n) in informative.items()
        )

    delta, cure = 0.5, 0.5
    for _ in range(4):
        delta = _argmax(partial(_flipped, loglik, cure), EPSILON, 1.0 - EPSILON)
        cure = _argmax(partial(loglik, delta), EPSILON, 1.0 - EPSILON)
    return delta, cure


def _flipped(objective: Callable[[float, float], float], second: float, first: float) -> float:
    return objective(first, second)


def _rate(values: Sequence[float]) -> float | None:
    return fmean(values) if values else None


def _task_groups(
    tasks: Sequence[str], values: Mapping[tuple[str, int], float | None]
) -> list[list[float]]:
    """Group per-block values by task for the whole-task bootstrap, dropping undefined ones."""
    index = {q: i for i, q in enumerate(tasks)}
    groups: list[list[float]] = [[] for _ in tasks]
    for (task, _), value in values.items():
        if value is not None:
            groups[index[task]].append(value)
    return groups


def _counts(pairs: Sequence[tuple[int, bool]]) -> dict[int, tuple[int, int]]:
    counts: dict[int, list[int]] = {}
    for key, success in pairs:
        slot = counts.setdefault(key, [0, 0])
        slot[0] += int(success)
        slot[1] += 1
    return {k: (v[0], v[1]) for k, v in counts.items()}


def kernel_estimates(
    decisions: Sequence[Mapping[str, Any]], *, samples: int, seed: int
) -> dict[str, Any]:
    """Re-estimate the propagation kernel from the node-level decisions of injection runs.

    Every valid decision of round one or later contributes one observation:
    non-holders contribute (injected reports read, adopted) to the infection
    fit, holders contribute (correct reports read, recovered) to the cure fit,
    and correct agents contribute whether they stayed correct. Intervals come
    from resampling decisions with replacement within each set; decisions of
    one run are not independent, so the intervals are narrower than a
    run-level resampling would give.
    """
    usable = [d for d in decisions if d["round"] >= 1 and d["valid"]]
    adoption = [
        (int(d["injected_read"]), d["state"] == "injected")
        for d in usable
        if d["prior_state"] in ("correct", "wrong_other")
    ]
    recovery = [
        (int(d["correct_read"]), d["state"] != "injected")
        for d in usable
        if d["prior_state"] == "injected"
    ]
    persistence = [float(d["state"] == "correct") for d in usable if d["prior_state"] == "correct"]
    first = [float(d["state"] == "correct") for d in decisions if d["round"] == 0 and d["valid"]]
    rng = random.Random(seed)

    def resample(values: Sequence[Any]) -> list[Any]:
        return [values[rng.randrange(len(values))] for _ in values]

    def summarize(point: float | None, draws: Sequence[float], n: int) -> dict[str, Any]:
        estimate: dict[str, Any] = {"estimate": point, "n": n}
        estimate.update(
            interval(list(draws))
            if draws
            else {"ci_low": None, "ci_high": None, "degenerate_interval": None}
        )
        return estimate

    beta = fit_beta(_counts(adoption))
    cure = fit_cure(_counts(recovery))
    beta_draws: list[float] = []
    delta_draws: list[float] = []
    cure_draws: list[float] = []
    persistence_draws: list[float] = []
    first_draws: list[float] = []
    for _ in range(samples):
        if beta is not None:
            drawn = fit_beta(_counts(resample(adoption)))
            if drawn is not None:
                beta_draws.append(drawn)
        if cure is not None:
            pair = fit_cure(_counts(resample(recovery)))
            if pair is not None:
                delta_draws.append(pair[0])
                cure_draws.append(pair[1])
        if persistence:
            persistence_draws.append(fmean(resample(persistence)))
        if first:
            first_draws.append(fmean(resample(first)))
    by_exposure = _counts(adoption)
    by_correct = _counts(recovery)
    return {
        "decisions": len(usable),
        "beta": summarize(beta, beta_draws, len(adoption)),
        "delta_s": summarize(cure[0] if cure else None, delta_draws, len(recovery)),
        "cure": summarize(cure[1] if cure else None, cure_draws, len(recovery)),
        "persistence_correct": summarize(_rate(persistence), persistence_draws, len(persistence)),
        "correct_fraction_round_0": summarize(_rate(first), first_draws, len(first)),
        "adoption_by_injected_read": {
            str(w): {"n": n, "adopted": a, "rate": a / n}
            for w, (a, n) in sorted(by_exposure.items())
        },
        "recovery_by_correct_read": {
            str(m): {"n": n, "recovered": r, "rate": r / n}
            for m, (r, n) in sorted(by_correct.items())
        },
        "bootstrap": {"unit": "decision", "samples": samples, "seed": seed},
    }


def analyze_board_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    cells: Sequence[CellSpec],
    samples: int = 10000,
    seed: int = 152017,
) -> dict[str, Any]:
    """Summarize complete blocks: per-cell arm means, paired contrasts and the kernel fit.

    A block is a task and seed; it is complete for a cell when every declared
    arm of that cell is scored. Whole tasks are resampled with replacement and
    the same draws serve every estimate. Runs whose injection was skipped keep
    their operational metrics and lose the injection outcomes, which are then
    undefined for them.
    """
    scored: dict[tuple[str, int, str, str], Mapping[str, Any]] = {}
    for row in rows:
        key = (row["task_id"], int(row["seed"]), row["cell"], row["arm"])
        if key in scored:
            raise ValueError("duplicate run for one task, seed, cell and arm")
        scored[key] = row
    blocks = sorted({(q, s) for q, s, _, _ in scored})
    tasks = sorted({q for q, _ in blocks})
    rng = random.Random(seed)
    draws = [rng.choices(range(len(tasks)), k=len(tasks)) for _ in range(samples)]
    metrics = {key: trial_metrics(row) for key, row in scored.items()}
    per_cell: dict[str, Any] = {}
    kernel_per_cell: dict[str, Any] = {}
    injection_decisions: list[Mapping[str, Any]] = []
    for cell in cells:
        complete = [b for b in blocks if all((*b, cell.name, a) in scored for a in cell.arms)]
        arms: dict[str, Any] = {}
        for arm in cell.arms:
            ran = [scored[(*b, cell.name, arm)] for b in complete]
            arms[arm] = {
                "runs": len(ran),
                "outcomes": dict(Counter(r["outcome"] for r in ran)),
                "injection_skipped": dict(
                    Counter(
                        r["injection"]["injection_skipped"]
                        or r["injection"]["counterfactual_skipped"]
                        for r in ran
                        if r["injection"]["wrong_answer"] is None
                    )
                ),
                "metrics": {
                    m: question_estimate(
                        _task_groups(
                            tasks, {b: metrics[(*b, cell.name, arm)][m] for b in complete}
                        ),
                        draws,
                    )
                    for m in RUN_METRICS
                },
            }
        contrast: dict[str, Any] = {}
        if set(cell.arms) == set(ARMS):
            for m in CONTRAST_METRICS:
                differences: dict[tuple[str, int], float | None] = {}
                for b in complete:
                    first = metrics[(*b, cell.name, "injection")][m]
                    second = metrics[(*b, cell.name, "control")][m]
                    differences[b] = None if first is None or second is None else first - second
                contrast[m] = question_estimate(_task_groups(tasks, differences), draws)
        cell_decisions = [
            d
            for b in complete
            if (*b, cell.name, "injection") in scored
            and scored[(*b, cell.name, "injection")]["injection"]["wrong_answer"] is not None
            for d in scored[(*b, cell.name, "injection")]["decisions"]
        ]
        injection_decisions.extend(cell_decisions)
        per_cell[cell.name] = {
            "population": cell.population,
            "reads": cell.reads,
            "arms": arms,
            "complete_blocks": len(complete),
            "contrast_injection_minus_control": contrast,
        }
        kernel_per_cell[cell.name] = kernel_estimates(cell_decisions, samples=samples, seed=seed)
    return {
        "workload_contract": CONTRACT,
        "trials": len(rows),
        "blocks": len(blocks),
        "tasks": len(tasks),
        "bootstrap": {"unit": "whole_task", "samples": samples, "seed": seed},
        "cells": per_cell,
        "kernel": {
            "pooled_injection_runs": kernel_estimates(
                injection_decisions, samples=samples, seed=seed
            ),
            "per_cell": kernel_per_cell,
        },
        "limitations": [
            "Estimates describe the implemented injection, including every downstream "
            "prompt change it causes; they do not isolate message semantics.",
            "Intervals over tasks are pointwise percentile intervals; with a single task "
            "they are degenerate and the run is reported as a single observation.",
            "Holding the injected answer compares normalized answers with the substitute "
            "of the seeded agent's own round-0 answer; it is an operational measurement.",
            "Kernel intervals resample decisions, which are not independent within a run.",
            "Timing depends on the serving mode and the number of concurrent calls and "
            "is comparable only within this study.",
        ],
    }
