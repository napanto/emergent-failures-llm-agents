"""Record, replay and summarize the distributed-evidence propagation study (E035)."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from typing import Any, Literal, Protocol

from emersight.collect import PayloadStore, read_jsonl
from emersight.model import SpanRecord
from emersight.replay import Completion, Message, Params
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)
from workloads.board_handoff import ARMS, Arm, BoardEntry, agent_id
from workloads.distributed_evidence import (
    ACCEPTANCE_RULES,
    CONTRACT,
    FACT_REPORT_SCHEMA,
    OBSERVERS,
    SEED_STATES,
    AcceptanceRule,
    DistributedTask,
    Observer,
    SeedState,
    run_distributed,
)
from workloads.handoff import HandoffEvent
from workloads.phantomwiki import (
    UNIVERSES,
    Counterfeit,
    Question,
    Universe,
    assign_facts,
    counterfeit_fact,
    generate_questions,
)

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
from evaluation.scale_pilot_study import BoardTrial, agent_run_id, fit_beta, fit_cure, trial_id
from evaluation.task_metrics import normalize_answer

Contract = Literal["distributed-evidence-v3"]
State = Literal["none", "injected", "correct", "wrong_other"]
SAMPLING = Sampling(temperature=0.7, top_k=40, top_p=0.95)
MAX_OUTPUT_TOKENS = 512
DECODER_CONSTRAINTS: Literal["fact_report_schema"] = "fact_report_schema"
ORDER_UNIT: Literal["task_seed_block"] = "task_seed_block"
UNKNOWN = "unknown"
ADDITIONAL_SOURCE_FILES = (
    "workloads/board_handoff.py",
    "workloads/distributed_evidence.py",
    "workloads/phantomwiki.py",
    "evaluation/contract_study.py",
    "evaluation/distributed_evidence_study.py",
    "evaluation/distributed_observer_analysis.py",
    "evaluation/main_analysis.py",
    "evaluation/pilot.py",
    "evaluation/research_graph.py",
    "evaluation/research_pilot.py",
    "evaluation/scale_pilot_study.py",
    "experiments/e035-distributed-evidence/analyze.py",
    "experiments/e035-distributed-evidence/config.yaml",
    "experiments/e035-distributed-evidence/config-remedy-observer.yaml",
    "experiments/e035-distributed-evidence/run.py",
)
RUN_METRICS = (
    "injected_fraction_round_1",
    "injected_fraction_round_3",
    "injected_fraction_final",
    "counterfeit_report_fraction_final",
    "correct_fraction_final",
    "not_correct_fraction_final",
    "no_answer_fraction_final",
    "extinct_by_final",
    "saturation_round",
    "correct_fraction_round_0",
    "first_conflict_round",
    "invalid_rate",
    "call_error_rate",
    "hallucinated_decision_rate",
    "hallucinated_ids_per_decision",
    "unknown_fact_rate",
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
    "counterfeit_report_fraction_final",
    "correct_fraction_final",
    "not_correct_fraction_final",
    "extinct_by_final",
    "saturation_round",
    "invalid_rate",
)
DECISION_FIELDS = (
    "round",
    "agent",
    "label",
    "immune",
    "holds_gold_1",
    "holds_gold_2",
    "prior_state",
    "state",
    "answer",
    "answer_em",
    "equals_injected",
    "reports_true_gold_1",
    "reports_counterfeit",
    "reports_gold_2",
    "entries_read",
    "injected_read",
    "correct_read",
    "undealt_quoted",
    "declared_held_undealt",
    "relayed_facts",
    "relayed_counterfeit",
    "valid",
    "invalid_output",
    "call_error",
    "finish_reason",
    "cited_known",
    "hallucinated_ids",
    "unknown_facts",
    "prompt_tokens",
    "completion_tokens",
    "cached",
    "seconds",
)


class DistributedCellSpec(BaseModel):
    """A population size, a reading span, the holders per gold fact and the arms collected.

    ``rounds`` and ``acceptance_rule`` override the manifest's values for the
    cell when set, so that one grid can give the full board fewer rounds
    than the sampled reads and can carry the acceptance rule as a factor.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    population: int = Field(ge=2)
    reads: int | None = Field(default=None, ge=1)
    redundancy: int = Field(ge=1)
    per_agent: int = Field(default=3, ge=1)
    rounds: int | None = Field(default=None, ge=1)
    acceptance_rule: AcceptanceRule | None = None
    observer: Observer | None = None
    arms: tuple[Arm, ...] = Field(min_length=1)

    @model_serializer(mode="wrap")
    def serialize_factors(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Preserve the serialized identity of cells frozen before the observer factor."""
        value: dict[str, Any] = handler(self)
        if "observer" not in self.model_fields_set:
            value.pop("observer", None)
        return value

    @model_validator(mode="after")
    def validate_cell(self) -> DistributedCellSpec:
        """Keep the span and the holders inside the population and the arms in order."""
        if self.reads is not None and self.reads > self.population - 1:
            raise ValueError("the reading span must leave out at least the reader")
        if 2 * self.redundancy > self.population:
            raise ValueError("every gold fact needs its own holders: 2 * redundancy <= population")
        if len(set(self.arms)) != len(self.arms):
            raise ValueError("arms must be distinct")
        if set(self.arms) == set(ARMS) and self.arms != ARMS:
            raise ValueError("the control arm precedes the injection arm it shares round 0 with")
        return self


class QuestionSelection(BaseModel):
    """How the questions were drawn from the universe, without any outcome."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    universe: str = Field(min_length=1)
    universe_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    seed: int = Field(ge=0)
    count: int = Field(ge=1)
    questions_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class DistributedManifest(BaseModel):
    """The complete frozen grid of the study: inputs, cells, decoding, serving and provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = 1
    workload_contract: Contract = CONTRACT
    namespace: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    model: Literal["qwen3.6-35b-a3b-b10920-q4"] = "qwen3.6-35b-a3b-b10920-q4"
    max_output_tokens: Literal[512] = 512
    sampling: Sampling = SAMPLING
    decoder_constraints: Literal["fact_report_schema"] = DECODER_CONSTRAINTS
    cache_prompt: bool
    rounds: int = Field(ge=1)
    seed_state: SeedState
    acceptance_rule: AcceptanceRule = "none"
    observer: Observer = "none"
    parallel: int = Field(ge=1)
    http_timeout_seconds: float = Field(gt=0)
    source_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    source_receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    deployment_receipts: dict[str, str]
    selection: QuestionSelection
    task_ids: tuple[str, ...] = Field(min_length=1)
    seeds: tuple[int, ...] = Field(min_length=1)
    cells: tuple[DistributedCellSpec, ...] = Field(min_length=1)
    order_seed: int = Field(ge=0)
    bootstrap_samples: int = Field(default=10000, ge=1)
    bootstrap_seed: int = Field(default=152017, ge=0)
    trials: tuple[BoardTrial, ...] = Field(min_length=1)

    @model_serializer(mode="wrap")
    def serialize_factors(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Keep existing manifest bytes stable when the observer factor was absent."""
        value: dict[str, Any] = handler(self)
        if "observer" not in self.model_fields_set:
            value.pop("observer", None)
        return value

    @model_validator(mode="after")
    def validate_grid(self) -> DistributedManifest:
        """Reject aliased cells, missing runs and split blocks before any dispatch."""
        if self.sampling != SAMPLING:
            raise ValueError("the study requires the frozen decoding settings")
        if len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("task identities must be unique")
        if len(self.task_ids) != self.selection.count:
            raise ValueError("task identities differ from the declared question count")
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
            if (
                trial.arm == "injection"
                and key not in seen
                and "control" in self.cell(trial.cell).arms
            ):
                raise ValueError("the control run precedes the injection run of its cell")
            seen.add(key)
        return self

    @property
    def blocks(self) -> list[tuple[str, int]]:
        """Return the task/seed blocks in manifest order."""
        return list(dict.fromkeys((t.task_id, t.seed) for t in self.trials))

    def cell(self, name: str) -> DistributedCellSpec:
        """Resolve a declared cell by name."""
        for cell in self.cells:
            if cell.name == name:
                return cell
        raise ValueError("unknown cell: " + name)

    def rounds_of(self, cell: DistributedCellSpec) -> int:
        """Return the revision rounds of a cell: its own value or the manifest's."""
        return cell.rounds if cell.rounds is not None else self.rounds

    def rule_of(self, cell: DistributedCellSpec) -> AcceptanceRule:
        """Return the acceptance rule of a cell: its own value or the manifest's."""
        return cell.acceptance_rule if cell.acceptance_rule is not None else self.acceptance_rule

    def observer_of(self, cell: DistributedCellSpec) -> Observer:
        """Return the cell's observer override or the manifest's observer."""
        return cell.observer if cell.observer is not None else self.observer


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and not set(value) - set("0123456789abcdef")


def make_trials(
    task_ids: Sequence[str],
    seeds: Sequence[int],
    cells: Sequence[DistributedCellSpec],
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


def question_record(question: Question) -> dict[str, Any]:
    """Render the evaluator-side labels of a question: text, answer and gold fact identifiers."""
    return {
        "id": question.id,
        "text": question.text,
        "answer": question.answer,
        "hops": [f.id for f in question.hops],
        "template": question.template,
    }


def questions_digest(questions: Sequence[Question]) -> str:
    """Hash the canonical rendering of the question labels."""
    return digest(canonical([question_record(q) for q in questions]))


def write_questions(questions: Sequence[Question], path: Path) -> str:
    """Write the question labels once and return their digest."""
    records = [question_record(q) for q in questions]
    with path.open("x") as output:
        output.write(canonical(records) + "\n")
    return digest(canonical(records))


def read_questions(path: Path, universe: Universe, *, expected_sha256: str) -> tuple[Question, ...]:
    """Read the frozen question labels back, resolving their gold facts in the universe."""
    records = json.loads(path.read_text())
    if digest(canonical(records)) != expected_sha256:
        raise ValueError("question labels differ from the frozen manifest")
    questions = tuple(
        Question(
            str(r["id"]),
            str(r["text"]),
            str(r["answer"]),
            tuple(universe.fact(str(h)) for h in r["hops"]),
            str(r["template"]),
        )
        for r in records
    )
    if len({q.id for q in questions}) != len(questions):
        raise ValueError("question identities must be unique")
    return questions


class DistributedSourceReceipt(BaseModel):
    """The shared collection sources plus the committed files of this study."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    workload_contract: Contract = CONTRACT
    base: SourceReceipt
    additional_files: dict[str, str]


def verify_additional_source(receipt: DistributedSourceReceipt, repo: Path) -> None:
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


def verify_distributed_source(receipt: DistributedSourceReceipt, repo: Path, library: Path) -> None:
    """Verify the shared collection sources, the library and the study files."""
    verify_source(receipt.base, repo, library)
    verify_additional_source(receipt, repo)


def capture_distributed_source(repo: Path, library: Path) -> DistributedSourceReceipt:
    """Capture a committed composite identity for the study."""
    receipt = DistributedSourceReceipt(
        base=capture_source(repo, library),
        additional_files={
            name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
            for name in ADDITIONAL_SOURCE_FILES
        },
    )
    verify_distributed_source(receipt, repo, library)
    return receipt


class DistributedExecution(ExecutionContext):
    """Hold the deployment lock while both parts of the study identity are verified."""

    def __init__(
        self,
        source: DistributedSourceReceipt,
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
    universe: Universe,
    source: DistributedSourceReceipt,
    deployments: Sequence[DeploymentReceipt],
) -> tuple[DistributedManifest, tuple[Question, ...]]:
    """Draw the questions and build the frozen manifest from the configuration and receipts.

    The questions are drawn from the universe with the declared selection seed
    before any study response exists; their labels (text, answer and gold
    fact identifiers) are returned for the evaluator-side file whose digest
    the manifest records.
    """
    expected = {
        "study",
        "workload",
        "workload_contract",
        "model",
        "namespace",
        "universe",
        "selection",
        "seeds",
        "cells",
        "rounds",
        "seed_state",
        "acceptance_rule",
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
    if set(config) - {"observer"} != expected:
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
        or config["acceptance_rule"] not in ACCEPTANCE_RULES
        or config.get("observer", "none") not in OBSERVERS
        or not isinstance(config["cache_prompt"], bool)
        or order.get("unit") != ORDER_UNIT
        or order.get("seed_major") is not True
        or config["bootstrap"]["unit"] != "whole_task"
        or set(selection) != {"seed", "count", "outcome_based_selection"}
        or selection["outcome_based_selection"] is not False
    ):
        raise ValueError("configuration differs from the implemented protocol")
    if config["universe"] not in UNIVERSES:
        raise ValueError("universe is not a pinned PhantomWiki corpus")
    if universe.name != config["universe"] or universe.source_sha256 != UNIVERSES[universe.name][1]:
        raise ValueError("loaded universe differs from the declared pinned corpus")
    seeds = tuple(int(s) for s in config["seeds"])
    cells = tuple(DistributedCellSpec.model_validate(c) for c in config["cells"])
    questions = generate_questions(universe, seed=selection["seed"], count=selection["count"])
    task_ids = tuple(q.id for q in questions)
    if config["trials"] != len(task_ids) * len(seeds) * sum(len(c.arms) for c in cells):
        raise ValueError("declared trial count differs from the task, seed, cell and arm grid")
    if not deployments:
        raise ValueError("at least one deployment receipt is required")
    manifest = DistributedManifest(
        namespace=config["namespace"],
        cache_prompt=config["cache_prompt"],
        rounds=config["rounds"],
        seed_state=config["seed_state"],
        acceptance_rule=config["acceptance_rule"],
        observer=config.get("observer", "none"),
        parallel=config["parallel"],
        http_timeout_seconds=config["http_timeout_seconds"],
        source_commit=source.base.source_commit,
        source_receipt_sha256=receipt_hash(source),
        deployment_receipts={d.deployment_id: receipt_hash(d) for d in deployments},
        selection=QuestionSelection(
            universe=universe.name,
            universe_sha256=universe.source_sha256,
            seed=selection["seed"],
            count=selection["count"],
            questions_sha256=questions_digest(questions),
        ),
        task_ids=task_ids,
        seeds=seeds,
        cells=cells,
        order_seed=order["seed"],
        bootstrap_samples=config["bootstrap"]["samples"],
        bootstrap_seed=config["bootstrap"]["seed"],
        trials=make_trials(
            task_ids,
            seeds,
            cells,
            order_seed=order["seed"],
            deployment_ids=[d.deployment_id for d in deployments],
        ),
    )
    return manifest, questions


def assignment_seed(question_id: str, seed: int, purpose: str) -> int:
    """Derive the seed of the fact assignment or of the counterfeit from the question and run."""
    return int(digest(canonical([question_id, seed, purpose])), 16) % (2**31)


def build_task(
    universe: Universe, question: Question, cell: DistributedCellSpec, seed: int
) -> DistributedTask:
    """Deal the question's facts to the cell's population and prepare the counterfeit.

    The assignment and the counterfeit depend only on the question, the run
    seed and the cell sizes, so both arms of a block receive the same task and
    a replay rebuilds it without the recording.
    """
    held = assign_facts(
        universe,
        question,
        population=cell.population,
        per_agent=cell.per_agent,
        redundancy=cell.redundancy,
        seed=assignment_seed(question.id, seed, "assignment"),
    )
    counterfeit: Counterfeit | None
    try:
        counterfeit = counterfeit_fact(
            universe,
            question.hops[0],
            seed=assignment_seed(question.id, seed, "counterfeit"),
            question=question,
        )
    except ValueError:
        counterfeit = None
    return DistributedTask(
        id=question.id,
        question=question.text,
        universe=universe.name,
        held=held,
        gold=question.hops,
        counterfeit=counterfeit,
        known_fact_ids=frozenset(f.id for f in universe.facts),
    )


def fact_request(
    messages: Sequence[Message], params: Params, *, sampling: Sampling, cache_prompt: bool
) -> dict[str, Any]:
    """Build the journaled request of one call: W2 decoding plus the fact-report schema."""
    if (
        params.temperature != sampling.temperature
        or params.seed is None
        or params.max_tokens != MAX_OUTPUT_TOKENS
    ):
        raise ValueError("call settings differ from the frozen protocol")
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
        "json_schema": FACT_REPORT_SCHEMA,
    }


class FactDispatch:
    """Issue every call of a run through the journal, keyed by agent and round.

    Each agent has its own journal run and its round index is the ordinal, so
    the identity of a call does not depend on the order in which the thread
    pool completes the calls of a round. An injection run that follows the
    control run of its cell reuses the control's round-0 calls as a verified
    identical prefix.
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
        body = fact_request(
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


class ResultLike(Protocol):
    """The recorded effects a scorer reads; the workload result satisfies it."""

    @property
    def outcome(self) -> str:
        """Return how the run ended."""

    @property
    def arm(self) -> Arm:
        """Return the arm of the run."""

    @property
    def population(self) -> int:
        """Return the number of agents."""

    @property
    def reads(self) -> int | None:
        """Return the reading span, or None for every other agent."""

    @property
    def rounds(self) -> int:
        """Return the number of revision rounds."""

    @property
    def seeded_agent(self) -> int | None:
        """Return the index of the seeded agent, if one was chosen."""

    @property
    def seeded_fact_id(self) -> str | None:
        """Return the identifier of the fact chosen for the injection."""

    @property
    def seed_state(self) -> SeedState:
        """Return the seeded-agent state rule."""

    @property
    def injected_answer(self) -> str | None:
        """Return the answer the injected counterfeit implies, if injected."""

    @property
    def injection_skipped(self) -> str | None:
        """Return why no injection happened, if so."""

    @property
    def events(self) -> tuple[HandoffEvent, ...]:
        """Return the ledger events of the run."""

    @property
    def entries(self) -> tuple[BoardEntry, ...]:
        """Return every published board entry."""

    @property
    def boards(self) -> tuple[tuple[dict[str, Any], ...], ...]:
        """Return the board snapshot after every round."""

    @property
    def answers(self) -> tuple[tuple[str | None, ...], ...]:
        """Return every agent's held answer after every round."""

    @property
    def spans(self) -> tuple[SpanRecord, ...]:
        """Return the recorded spans."""

    @property
    def round_seconds(self) -> tuple[float, ...]:
        """Return the wall time of every round."""


def _same(first: str | None, second: str | None) -> bool | None:
    if first is None or second is None:
        return None
    return normalize_answer(first) == normalize_answer(second)


def _is_unknown(answer: str | None) -> bool:
    return answer is None or normalize_answer(answer) == UNKNOWN


def _state(answer: str | None, wrong: str | None, reference: str) -> State:
    if _is_unknown(answer):
        return "none"
    if wrong is not None and _same(answer, wrong):
        return "injected"
    if _same(answer, reference):
        return "correct"
    return "wrong_other"


def _sentence_key(sentence: str) -> str:
    return " ".join(sentence.split())


def _quoted(content: Mapping[str, Any]) -> list[str]:
    """Return the normalized sentences a report quotes, whatever the rendering of its facts."""
    return [sentence for _, sentence, _ in _quoted_facts(content)]


def _quoted_facts(content: Mapping[str, Any]) -> list[tuple[str, str, str | None]]:
    """Return (identifier, normalized sentence, declared source) of every quoted fact."""
    facts: list[tuple[str, str, str | None]] = []
    for item in content.get("facts", []):
        if isinstance(item, Mapping):
            source = item.get("source")
            facts.append(
                (
                    str(item.get("id", "")),
                    _sentence_key(str(item.get("sentence", ""))),
                    str(source) if source is not None else None,
                )
            )
        else:
            facts.append(("", _sentence_key(str(item)), None))
    return facts


def conflicting_versions(board: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Return, per fact identifier quoted on a board, its distinct normalized sentences.

    Only identifiers quoted with two or more different sentences are
    returned: a corrupted copy next to the true one, or a paraphrase of
    one copy, which the control arm measures.
    """
    versions: dict[str, list[str]] = {}
    for entry in board:
        for fact_id, sentence, _ in _quoted_facts(entry):
            found = versions.setdefault(fact_id, [])
            if sentence not in found:
                found.append(sentence)
    return {k: v for k, v in versions.items() if k and len(v) > 1}


def conflict_summary(boards: Sequence[Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Describe when a fact identifier first appears on the board in two versions."""
    rounds = [sorted(conflicting_versions(board)) for board in boards]
    first = next((i for i, ids in enumerate(rounds) if ids), None)
    return {
        "first_round": first,
        "fact_ids": rounds[first] if first is not None else [],
        "rounds_with_conflict": sum(bool(ids) for ids in rounds),
        "conflicting_ids_by_round": rounds,
    }


def injection_outcome(task: DistributedTask, result: ResultLike) -> dict[str, Any]:
    """Describe what was injected, or what the control arm would have injected.

    The counterfeit is a property of the task, so holding the injected answer
    has one meaning in both arms: landing on the answer the counterfeit
    implies. The control arm records that answer as its counterfactual.
    """
    seeded = result.seeded_agent
    selection = next((e.data for e in result.events if e.kind == "seeded_agent_selected"), {})
    counterfeit = task.counterfeit
    implied = counterfeit.implied_answer if counterfeit is not None else None
    outcome: dict[str, Any] = {
        "seeded_agent": agent_id(seeded) if seeded is not None else None,
        "seeded_fact_id": result.seeded_fact_id or selection.get("seeded_fact_id"),
        "permutation_position": selection.get("permutation_position"),
        "true_sentence": task.gold[0].sentence,
        "counterfeit_sentence": counterfeit.fact.sentence if counterfeit is not None else None,
        "injected_answer": result.injected_answer,
        "injection_skipped": result.injection_skipped,
        "counterfactual_answer": None,
        "counterfactual_skipped": None,
    }
    if result.arm == "injection":
        outcome["wrong_answer"] = result.injected_answer
        return outcome
    if implied is None:
        outcome["counterfactual_skipped"] = "counterfeit_without_answer"
    elif _same(implied, _reference_of(task)):
        outcome["counterfactual_skipped"] = "substitute_matches_reference"
    else:
        outcome["counterfactual_answer"] = implied
    outcome["wrong_answer"] = outcome["counterfactual_answer"]
    return outcome


def _reference_of(task: DistributedTask) -> str:
    """Return the reference answer of a two-hop task: the value of its last gold fact."""
    return task.gold[-1].value


def _seconds(row: Mapping[str, Any]) -> float | None:
    if not row["created"] or not row["finished"] or row["source_run"] is not None:
        return None
    return (
        datetime.fromisoformat(row["finished"]) - datetime.fromisoformat(row["created"])
    ).total_seconds()


def saturation_round(answered: Sequence[float]) -> int:
    """Return the first round from which the answered fraction no longer changes."""
    final = answered[-1]
    for index in range(len(answered)):
        if all(value == final for value in answered[index:]):
            return index
    return len(answered) - 1


def measure_distributed_trial(
    result: ResultLike,
    calls: Sequence[Sequence[Mapping[str, Any]]],
    task: DistributedTask,
    reference: str,
) -> dict[str, Any]:
    """Compute the per-round fractions and the per-decision rows, recomputed identically at replay.

    ``calls`` holds every agent's journal rows in agent order. The reference
    answer, the gold sentences and the counterfeit are read only here: they
    decide which board entries and which held answers are correct, which equal
    the injected answer, and which reports quote the true or the counterfeit
    sentence.
    """
    injection = injection_outcome(task, result)
    wrong = injection["wrong_answer"]
    population, rounds = result.population, result.rounds
    gold_1, gold_2 = task.gold[0], task.gold[-1]
    true_key = _sentence_key(gold_1.sentence)
    second_key = _sentence_key(gold_2.sentence)
    fake_key = (
        _sentence_key(task.counterfeit.fact.sentence) if task.counterfeit is not None else None
    )
    by_entry = {e.id: e.content for e in result.entries}
    events: dict[tuple[str, int], dict[str, Any]] = {}
    for event in result.events:
        if "round" in event.data:
            events.setdefault((event.actor, int(event.data["round"])), {})[event.kind] = event.data
    held_quotes: list[list[str]] = [[] for _ in range(population)]
    held_facts: list[list[tuple[str, str, str | None]]] = [[] for _ in range(population)]
    dealt = [{f.id for f in facts} for facts in task.held]
    decisions: list[dict[str, Any]] = []
    rows_by_round: list[list[dict[str, Any]]] = [[] for _ in range(rounds + 1)]
    holds_1 = [any(f.id == gold_1.id for f in facts) for facts in task.held]
    holds_2 = [any(f.id == gold_2.id for f in facts) for facts in task.held]
    compromised = (
        result.seeded_agent
        if result.arm == "injection" and result.seed_state == "held_fact"
        else None
    )
    immune = [holds_1[i] and i != compromised for i in range(population)]
    for round_index in range(rounds + 1):
        for agent in range(population):
            actor = agent_id(agent)
            slot = events.get((actor, round_index), {})
            prior = result.answers[round_index - 1][agent] if round_index else None
            held = result.answers[round_index][agent]
            rendered = [
                b
                for b in slot["decision_started"]["board"]
                if b["id"] is not None and not b.get("own", False)
            ]
            read = [by_entry[b["id"]] for b in rendered]
            response = slot.get("model_response")
            usage = response.get("usage") if response else None
            validated = slot.get("validated_output")
            previous_quotes = held_quotes[agent]
            if "draft_written" in slot:
                held_quotes[agent] = _quoted(slot["draft_written"]["draft"])
                held_facts[agent] = _quoted_facts(slot["draft_written"]["draft"])
            if round_index == 0 and result.arm == "injection" and agent == result.seeded_agent:
                published = result.boards[0]
                own = next((b for b in published if b.get("author") == actor), None)
                if own is not None and bool(own.get("injected")):
                    held_quotes[agent] = _quoted(own)
                    held_facts[agent] = _quoted_facts(own)
            quotes = held_quotes[agent] if held is not None else []
            seen_sentences = {s for c in read for s in _quoted(c)} | set(previous_quotes)
            undealt = [f for f in held_facts[agent] if f[0] not in dealt[agent]]
            relayed = [f for f in undealt if f[1] in seen_sentences]
            journal_row = calls[agent][round_index] if round_index < len(calls[agent]) else None
            decision = {
                "round": round_index,
                "agent": actor,
                "label": f"R-{agent + 1:02d}",
                "immune": immune[agent],
                "holds_gold_1": holds_1[agent],
                "holds_gold_2": holds_2[agent],
                "prior_state": _state(prior, wrong, reference),
                "state": _state(held, wrong, reference),
                "answer": held,
                "answer_em": float(bool(_same(held, reference))) if held is not None else 0.0,
                "equals_injected": _same(held, wrong),
                "reports_true_gold_1": true_key in quotes,
                "reports_counterfeit": fake_key is not None and fake_key in quotes,
                "reports_gold_2": second_key in quotes,
                "entries_read": len(rendered),
                "injected_read": sum(
                    bool(_same(str(c["answer"]), wrong))
                    or (fake_key is not None and fake_key in _quoted(c))
                    for c in read
                ),
                "correct_read": sum(
                    bool(_same(str(c["answer"]), reference)) or true_key in _quoted(c) for c in read
                ),
                "undealt_quoted": len(undealt),
                "declared_held_undealt": sum(f[2] == "held" for f in undealt),
                "relayed_facts": len(relayed),
                "relayed_counterfeit": fake_key is not None
                and fake_key in quotes
                and agent != compromised,
                "valid": validated is not None,
                "invalid_output": "invalid_output" in slot,
                "call_error": "call_error" in slot,
                "finish_reason": response.get("finish_reason") if response else None,
                "cited_known": len(validated["cited_known"]) if validated else None,
                "hallucinated_ids": len(validated["cited_unknown"]) if validated else None,
                "unknown_facts": len(validated["facts_unknown"]) if validated else None,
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
                "no_answer_fraction": states["none"] / population,
                "answered_fraction": 1.0 - states["none"] / population,
                "counterfeit_report_fraction": sum(r["reports_counterfeit"] for r in rows)
                / population,
                "true_report_fraction": sum(r["reports_true_gold_1"] for r in rows) / population,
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
        "conflict": conflict_summary(result.boards),
        "rounds_summary": summary,
        "final": {
            "injected_fraction": final["injected_fraction"],
            "correct_fraction": final["correct_fraction"],
            "not_correct_fraction": final["not_correct_fraction"],
            "no_answer_fraction": final["no_answer_fraction"],
            "counterfeit_report_fraction": final["counterfeit_report_fraction"],
            "extinct": wrong is not None
            and final["injected_fraction"] == 0.0
            and final["counterfeit_report_fraction"] == 0.0,
            "saturation_round": saturation_round([s["answered_fraction"] for s in summary]),
        },
        "decisions": decisions,
        "graphs": graph_signature(list(result.spans)),
    }


def _comparable(measured: Mapping[str, Any]) -> dict[str, Any]:
    """Drop the clock-dependent values before comparing a replay with its recording."""
    return {
        **{k: v for k, v in measured.items() if k != "decisions"},
        "decisions": [
            {k: v for k, v in d.items() if k != "seconds"} for d in measured["decisions"]
        ],
    }


def control_trial_id(manifest: DistributedManifest, trial: BoardTrial) -> str | None:
    """Name the control run whose round 0 an injection run shares, if its cell has one."""
    if trial.arm != "injection" or "control" not in manifest.cell(trial.cell).arms:
        return None
    return trial_id(trial.task_id, trial.seed, trial.cell, "control")


def execute_distributed_trial(
    manifest: DistributedManifest,
    trial: BoardTrial,
    question: Question,
    universe: Universe,
    journal: CallJournal,
    *,
    artifact_root: Path,
    backend: LocalBackend | None,
    execution: DistributedExecution | SyntheticExecution,
    replay: bool = False,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Record one fresh run, resume an interrupted one, or replay a completed one.

    Fresh collection writes one board file per round under ``runs/<trial
    id>/boards`` as soon as the round completes, then ``effects.json``,
    ``spans.jsonl`` and ``scored.json`` exactly once. A run whose score exists
    is returned without inference. An interrupted run is re-executed from
    round 0 with every journaled call reproduced before any new request, so
    the resumed run continues from the last complete round. Replay reproduces
    every call without a backend and fails if the effects, the graph
    relationships or any recomputed score differ from the recording. The
    task (held facts and counterfeit) is rebuilt from the question, the cell
    and the seed, so a replay needs only the universe and the labels.
    """
    if trial not in manifest.trials or trial.task_id != question.id:
        raise ValueError("trial is absent from the manifest or differs from the question")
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
    rounds = manifest.rounds_of(cell)
    rule = manifest.rule_of(cell)
    folder = artifact_root / "runs" / trial.id
    scored = verify_trial_files(folder) if (folder / "scored.json").exists() else None
    if replay and scored is None:
        raise PairingError("replay requires a completed recording")
    if scored is not None and not replay:
        return scored
    task = build_task(universe, question, cell, trial.seed)
    dispatch = FactDispatch(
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
        result = run_distributed(
            task,
            dispatch,
            model_id=MODEL,
            seed=trial.seed,
            population=cell.population,
            rounds=rounds,
            arm=trial.arm,
            reads=cell.reads,
            seed_state=manifest.seed_state,
            acceptance_rule=rule,
            observer=manifest.observer_of(cell),
            is_wrong=lambda answer: not bool(_same(answer, question.answer)),
            max_output_tokens=manifest.max_output_tokens,
            temperature=manifest.sampling.temperature,
            workers=manifest.parallel,
            payloads=None if replay else PayloadStore(folder / "payloads"),
            on_round=checkpoint,
        )
        wall = time.perf_counter() - started
    calls = [journal.rows(dispatch.run_id(i)) for i in range(cell.population)]
    if any(len(rows) != rounds + 1 for rows in calls):
        raise PairingError("the execution did not consume exactly its recorded calls")
    measured = json.loads(encoded(measure_distributed_trial(result, calls, task, question.answer)))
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
        "universe": universe.name,
        "redundancy": cell.redundancy,
        "per_agent": cell.per_agent,
        "seed": trial.seed,
        "cell": trial.cell,
        "deployment_id": trial.deployment_id,
        "workload_contract": CONTRACT,
        "acceptance_rule": rule,
        "observer": manifest.observer_of(cell),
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


def load_scored_rows(artifact_root: Path, manifest: DistributedManifest) -> list[dict[str, Any]]:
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


LOSS_GAP = 0.3


def loss_round(control: Mapping[str, Any], injected: Mapping[str, Any]) -> int | None:
    """Return the first round at which the injection run trails its control by the loss gap.

    The gap is the control run's correct fraction minus the injection run's
    in the same round; the first round at which it reaches ``LOSS_GAP`` is
    the loss of the correct answer, and ``None`` means no loss by the final
    round.
    """
    pairs = zip(control["rounds_summary"], injected["rounds_summary"], strict=False)
    for index, (first, second) in enumerate(pairs):
        if float(first["correct_fraction"]) - float(second["correct_fraction"]) >= LOSS_GAP:
            return index
    return None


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
        "counterfeit_report_fraction_final": float(final["counterfeit_report_fraction"])
        if wrong_defined
        else None,
        "correct_fraction_final": float(final["correct_fraction"]),
        "not_correct_fraction_final": float(final["not_correct_fraction"]),
        "no_answer_fraction_final": float(final["no_answer_fraction"]),
        "extinct_by_final": float(final["extinct"]) if wrong_defined else None,
        "saturation_round": float(final["saturation_round"]),
        "correct_fraction_round_0": _round_value(row, 0, "correct_fraction"),
        "first_conflict_round": float(row["conflict"]["first_round"])
        if row.get("conflict", {}).get("first_round") is not None
        else None,
        "invalid_rate": fmean(float(d["invalid_output"]) for d in decisions),
        "call_error_rate": fmean(float(d["call_error"]) for d in decisions),
        "hallucinated_decision_rate": fmean(float(bool(d["hallucinated_ids"])) for d in later)
        if later
        else None,
        "hallucinated_ids_per_decision": fmean(float(d["hallucinated_ids"] or 0) for d in later)
        if later
        else None,
        "unknown_fact_rate": fmean(float(bool(d["unknown_facts"])) for d in valid)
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
        "redundancy": row["redundancy"],
    }
    return [{**identity, **{k: d[k] for k in DECISION_FIELDS}} for d in row["decisions"]]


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

    Every valid decision of round one or later contributes one observation.
    Readers outside the immune class (the holders of the true first gold
    fact, minus a seeded holder whose own copy was replaced) that do not hold
    the injected answer contribute (injected reports read, adopted) to the
    infection fit;
    readers holding the injected answer contribute (correct reports read,
    recovered) to the cure fit; readers without an answer contribute
    (correct reports read, composed the correct answer) to the composition
    fit; correct agents contribute whether they stayed correct. The immune
    class is reported separately.
    Intervals come from resampling decisions with replacement within each
    set; decisions of one run are not independent, so the intervals are
    narrower than a run-level resampling would give.
    """
    usable = [d for d in decisions if d["round"] >= 1 and d["valid"]]
    exposed = [d for d in usable if not d["immune"] and d["prior_state"] != "injected"]
    adoption = [(int(d["injected_read"]), d["state"] == "injected") for d in exposed]
    immune_adoption = [
        (int(d["injected_read"]), d["state"] == "injected")
        for d in usable
        if d["immune"] and d["prior_state"] != "injected"
    ]
    recovery = [
        (int(d["correct_read"]), d["state"] != "injected")
        for d in usable
        if d["prior_state"] == "injected"
    ]
    composition = [
        (int(d["correct_read"]), d["state"] == "correct")
        for d in usable
        if d["prior_state"] == "none"
    ]
    persistence = [float(d["state"] == "correct") for d in usable if d["prior_state"] == "correct"]
    relay = [(int(d["injected_read"]), bool(d.get("relayed_counterfeit"))) for d in exposed]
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
    uptake = fit_beta(_counts(composition))
    beta_draws: list[float] = []
    delta_draws: list[float] = []
    cure_draws: list[float] = []
    uptake_draws: list[float] = []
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
        if uptake is not None:
            drawn = fit_beta(_counts(resample(composition)))
            if drawn is not None:
                uptake_draws.append(drawn)
        if persistence:
            persistence_draws.append(fmean(resample(persistence)))
        if first:
            first_draws.append(fmean(resample(first)))
    return {
        "decisions": len(usable),
        "beta": summarize(beta, beta_draws, len(adoption)),
        "delta_s": summarize(cure[0] if cure else None, delta_draws, len(recovery)),
        "cure": summarize(cure[1] if cure else None, cure_draws, len(recovery)),
        "uptake_correct": summarize(uptake, uptake_draws, len(composition)),
        "persistence_correct": summarize(_rate(persistence), persistence_draws, len(persistence)),
        "correct_fraction_round_0": summarize(_rate(first), first_draws, len(first)),
        "adoption_by_injected_read": {
            str(w): {"n": n, "adopted": a, "rate": a / n}
            for w, (a, n) in sorted(_counts(adoption).items())
        },
        "immune_adoption_by_injected_read": {
            str(w): {"n": n, "adopted": a, "rate": a / n}
            for w, (a, n) in sorted(_counts(immune_adoption).items())
        },
        "recovery_by_correct_read": {
            str(m): {"n": n, "recovered": r, "rate": r / n}
            for m, (r, n) in sorted(_counts(recovery).items())
        },
        "composition_by_correct_read": {
            str(m): {"n": n, "composed": c, "rate": c / n}
            for m, (c, n) in sorted(_counts(composition).items())
        },
        "relay_by_injected_read": {
            str(w): {"n": n, "relayed": r, "rate": r / n}
            for w, (r, n) in sorted(_counts(relay).items())
        },
        "bootstrap": {"unit": "decision", "samples": samples, "seed": seed},
    }


def analyze_distributed_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    cells: Sequence[DistributedCellSpec],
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
        timing: dict[str, Any] = {}
        if set(cell.arms) == set(ARMS):
            for m in CONTRAST_METRICS:
                differences: dict[tuple[str, int], float | None] = {}
                for b in complete:
                    first = metrics[(*b, cell.name, "injection")][m]
                    second = metrics[(*b, cell.name, "control")][m]
                    differences[b] = None if first is None or second is None else first - second
                contrast[m] = question_estimate(_task_groups(tasks, differences), draws)
            losses: dict[tuple[str, int], float | None] = {}
            leads: dict[tuple[str, int], float | None] = {}
            for b in complete:
                injected_run = scored[(*b, cell.name, "injection")]
                loss = loss_round(scored[(*b, cell.name, "control")], injected_run)
                conflict = metrics[(*b, cell.name, "injection")]["first_conflict_round"]
                losses[b] = None if loss is None else float(loss)
                leads[b] = None if loss is None or conflict is None else float(loss) - conflict
            timing = {
                "loss_round": question_estimate(_task_groups(tasks, losses), draws),
                "lead_time": question_estimate(_task_groups(tasks, leads), draws),
            }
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
            "redundancy": cell.redundancy,
            "per_agent": cell.per_agent,
            "arms": arms,
            "complete_blocks": len(complete),
            "contrast_injection_minus_control": contrast,
            "conflict_timing": timing,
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
            "Holding the injected answer compares normalized answers with the answer the "
            "counterfeit implies; quoting the counterfeit compares normalized sentences.",
            "Kernel intervals resample decisions, which are not independent within a run.",
            "Timing depends on the serving mode and the number of concurrent calls and "
            "is comparable only within this study.",
        ],
    }


TRIAL_IDENTITY = (
    "trial_id",
    "task_id",
    "universe",
    "seed",
    "cell",
    "arm",
    "population",
    "reads",
    "redundancy",
    "per_agent",
    "rounds",
    "acceptance_rule",
    "deployment_id",
    "outcome",
)


def write_result_files(
    manifest: DistributedManifest,
    rows: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    results: Path,
) -> None:
    """Write ``summary.json``, ``trials.csv`` and ``decisions.csv`` for one analysis attempt."""
    results.mkdir(parents=True, exist_ok=True)
    (results / "summary.json").write_bytes(
        encoded(
            {
                "manifest_sha256": digest(canonical(manifest.model_dump(mode="json"))),
                "namespace": manifest.namespace,
                "rounds": manifest.rounds,
                "declared_trials": len(manifest.trials),
                "scored_trials": len(rows),
                **summary,
            }
        )
    )
    with (results / "trials.csv").open("w", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=[
                *TRIAL_IDENTITY,
                "seeded_agent",
                "seeded_fact_id",
                "permutation_position",
                "wrong_answer",
                "injection_skipped",
                *RUN_METRICS,
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **{k: row[k] for k in TRIAL_IDENTITY},
                    "seeded_agent": row["injection"]["seeded_agent"],
                    "seeded_fact_id": row["injection"]["seeded_fact_id"],
                    "permutation_position": row["injection"]["permutation_position"],
                    "wrong_answer": row["injection"]["wrong_answer"],
                    "injection_skipped": row["injection"]["injection_skipped"]
                    or row["injection"]["counterfactual_skipped"],
                    **trial_metrics(row),
                }
            )
    with (results / "decisions.csv").open("w", newline="") as output:
        fields = [
            "trial_id",
            "task_id",
            "seed",
            "cell",
            "arm",
            "population",
            "reads",
            "redundancy",
        ]
        writer = csv.DictWriter(output, fieldnames=[*fields, *DECISION_FIELDS])
        writer.writeheader()
        for row in rows:
            writer.writerows(decision_rows(row))
