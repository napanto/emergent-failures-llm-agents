"""Frozen manifest, task construction, scoring and analysis of E035."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml
from emersight.model import SpanRecord
from evaluation import distributed_evidence_study as study
from evaluation.distributed_evidence_study import (
    ADDITIONAL_SOURCE_FILES,
    DECISION_FIELDS,
    RUN_METRICS,
    DistributedCellSpec,
    DistributedManifest,
    DistributedSourceReceipt,
    QuestionSelection,
    analyze_distributed_rows,
    build_task,
    decision_rows,
    kernel_estimates,
    make_trials,
    measure_distributed_trial,
    prepare_manifest,
    read_questions,
    saturation_round,
    trial_metrics,
    write_questions,
    write_result_files,
)
from evaluation.handoff_identity import (
    REQUIRED_SOURCE_FILES,
    SourceReceipt,
    receipt_hash,
    synthetic_manifest_identity,
)
from evaluation.recording import canonical, digest
from evaluation.scale_pilot_study import trial_id
from workloads.board_handoff import Arm, BoardEntry, SeedState, agent_id
from workloads.distributed_evidence import CONTRACT, DistributedTask
from workloads.handoff import HandoffEvent
from workloads.phantomwiki import UNIVERSES, Question, generate_questions, parse_universe

from tests.test_handoff_identity import deployment_fixture

UNIVERSE_NAME = "depth_20_size_500_seed_1"


def article(title: str, *sentences: str) -> str:
    return "\n".join([f"# {title}", "", "## Facts", *sentences, ""])


ARTICLES = {
    "Ada Stone": article(
        "Ada Stone",
        "The mother of Ada Stone is Bea Stone.",
        "The husband of Ada Stone is Cal Stone.",
        "The friends of Ada Stone are Dan Hill, Fay Moss.",
        "The date of birth of Ada Stone is 0990-01-02.",
        "The occupation of Ada Stone is baker.",
        "The hobby of Ada Stone is chess.",
        "The gender of Ada Stone is female.",
    ),
    "Bea Stone": article(
        "Bea Stone",
        "The daughter of Bea Stone is Ada Stone.",
        "The date of birth of Bea Stone is 0960-03-04.",
        "The occupation of Bea Stone is florist.",
        "The hobby of Bea Stone is rowing.",
        "The gender of Bea Stone is female.",
    ),
    "Cal Stone": article(
        "Cal Stone",
        "The wife of Cal Stone is Ada Stone.",
        "The date of birth of Cal Stone is 0988-05-06.",
        "The occupation of Cal Stone is tailor.",
        "The hobby of Cal Stone is boxing.",
        "The gender of Cal Stone is male.",
    ),
    "Dan Hill": article(
        "Dan Hill",
        "The father of Dan Hill is Eli Hill.",
        "The friend of Dan Hill is Ada Stone.",
        "The date of birth of Dan Hill is 0992-07-08.",
        "The occupation of Dan Hill is miller.",
        "The hobby of Dan Hill is fishing.",
        "The gender of Dan Hill is male.",
    ),
    "Eli Hill": article(
        "Eli Hill",
        "The son of Eli Hill is Dan Hill.",
        "The date of birth of Eli Hill is 0961-09-10.",
        "The occupation of Eli Hill is smith.",
        "The hobby of Eli Hill is hiking.",
        "The gender of Eli Hill is male.",
    ),
    "Fay Moss": article(
        "Fay Moss",
        "The husband of Fay Moss is Gus Moss.",
        "The friend of Fay Moss is Ada Stone.",
        "The date of birth of Fay Moss is 0993-11-12.",
        "The occupation of Fay Moss is nurse.",
        "The hobby of Fay Moss is sailing.",
        "The gender of Fay Moss is female.",
    ),
    "Gus Moss": article(
        "Gus Moss",
        "The wife of Gus Moss is Fay Moss.",
        "The brother of Gus Moss is Hal Moss.",
        "The date of birth of Gus Moss is 0991-02-14.",
        "The occupation of Gus Moss is carpenter.",
        "The hobby of Gus Moss is singing.",
        "The gender of Gus Moss is male.",
    ),
    "Hal Moss": article(
        "Hal Moss",
        "The brother of Hal Moss is Gus Moss.",
        "The date of birth of Hal Moss is 0994-04-16.",
        "The occupation of Hal Moss is potter.",
        "The hobby of Hal Moss is skating.",
        "The gender of Hal Moss is male.",
    ),
    "Ida Moss": article(
        "Ida Moss",
        "The friend of Ida Moss is Hal Moss.",
        "The date of birth of Ida Moss is 0995-06-18.",
        "The occupation of Ida Moss is weaver.",
        "The hobby of Ida Moss is pottery.",
        "The gender of Ida Moss is female.",
    ),
}
UNIVERSE = parse_universe(UNIVERSE_NAME, UNIVERSES[UNIVERSE_NAME][1], ARTICLES)
CELL = DistributedCellSpec(
    name="P3", population=3, reads=None, redundancy=1, per_agent=2, arms=("control", "injection")
)
CELLS = (
    CELL,
    DistributedCellSpec(
        name="P4s2", population=4, reads=2, redundancy=2, per_agent=3, arms=("injection",)
    ),
)


def question_fixture() -> Question:
    return generate_questions(UNIVERSE, seed=5, count=3)[0]


def manifest_fixture(
    tasks: tuple[str, ...],
    cells: tuple[DistributedCellSpec, ...] = CELLS,
    namespace: str = "e035-test",
    trials: Sequence[Any] | None = None,
) -> DistributedManifest:
    provenance = synthetic_manifest_identity()
    receipts = {"synthetic-unit": digest("synthetic deployment:synthetic-unit")}
    receipts.update(provenance["deployment_receipts"])
    return DistributedManifest(
        namespace=namespace,
        cache_prompt=True,
        rounds=2,
        seed_state="report_and_state",
        parallel=3,
        http_timeout_seconds=30,
        source_commit="0" * 40,
        source_receipt_sha256=provenance["source_receipt_sha256"],
        deployment_receipts=receipts,
        selection=QuestionSelection(
            universe=UNIVERSE_NAME,
            universe_sha256=UNIVERSES[UNIVERSE_NAME][1],
            seed=5,
            count=len(tasks),
            questions_sha256="a" * 64,
        ),
        task_ids=tasks,
        seeds=(0,),
        cells=cells,
        order_seed=7,
        bootstrap_samples=20,
        bootstrap_seed=3,
        trials=tuple(trials)
        if trials is not None
        else make_trials(tasks, (0,), cells, order_seed=7, deployment_ids=("synthetic-unit",)),
    )


def test_cell_spec_rejects_spans_holders_and_arm_orders_outside_the_population() -> None:
    with pytest.raises(ValueError, match="reading span"):
        DistributedCellSpec(name="P3", population=3, reads=3, redundancy=1, arms=("control",))
    with pytest.raises(ValueError, match="redundancy"):
        DistributedCellSpec(name="P3", population=3, reads=None, redundancy=2, arms=("control",))
    with pytest.raises(ValueError, match="control arm precedes"):
        DistributedCellSpec(
            name="P4", population=4, reads=None, redundancy=2, arms=("injection", "control")
        )
    assert (
        DistributedCellSpec(name="P4", population=4, redundancy=2, arms=("control",)).per_agent == 3
    )


def test_manifest_requires_a_complete_grid_with_control_before_injection() -> None:
    question = question_fixture()
    manifest = manifest_fixture((question.id,))
    assert [t.arm for t in manifest.trials] == ["control", "injection", "injection"]
    assert manifest.blocks == [(question.id, 0)]
    assert manifest.cell("P4s2").redundancy == 2
    with pytest.raises(ValueError, match="pattern"):
        manifest_fixture((question.id,), namespace="E035-Test")
    swapped = (manifest.trials[1], manifest.trials[0], manifest.trials[2])
    with pytest.raises(ValueError, match="control run precedes"):
        manifest_fixture((question.id,), trials=swapped)
    with pytest.raises(ValueError, match="exactly once"):
        manifest_fixture((question.id,), trials=manifest.trials[:2])


def test_prepare_manifest_draws_questions_and_follows_the_configuration(tmp_path: Path) -> None:
    config_path = Path("experiments/e035-shared-board-population/config.yaml")
    config = yaml.safe_load(config_path.read_text())
    source = DistributedSourceReceipt(
        base=SourceReceipt(
            source_commit="1" * 40,
            library_commit="2" * 40,
            compendium_files={name: digest(name) for name in REQUIRED_SOURCE_FILES},
            library_files={"src/emersight/__init__.py": digest("library")},
        ),
        additional_files={name: digest(name) for name in ADDITIONAL_SOURCE_FILES},
    )
    deployment, _ = deployment_fixture()
    manifest, questions = prepare_manifest(
        config, universe=UNIVERSE, source=source, deployments=[deployment]
    )
    assert len(questions) == 10 == len(manifest.task_ids) == manifest.selection.count
    assert len(manifest.trials) == config["trials"] == 80
    assert [c.name for c in manifest.cells] == ["P100r2", "P100r2s5", "P100r4", "P100r4s5"]
    assert [(c.population, c.reads, c.redundancy) for c in manifest.cells] == [
        (100, None, 2),
        (100, 5, 2),
        (100, None, 4),
        (100, 5, 4),
    ]
    assert [manifest.rounds_of(c) for c in manifest.cells] == [7, 10, 7, 10]
    assert manifest.acceptance_rule == "none"
    assert all(manifest.rule_of(c) == "none" for c in manifest.cells)
    assert manifest.max_output_tokens == 512
    assert manifest.selection.universe == UNIVERSE_NAME
    assert manifest.selection.questions_sha256 == study.questions_digest(questions)
    assert manifest.source_receipt_sha256 == receipt_hash(source)
    assert manifest.deployment_receipts == {"unit-a": receipt_hash(deployment)}
    assert [t.arm for t in manifest.trials[:4]] == ["control", "injection", "control", "injection"]
    labels = tmp_path / "questions.json"
    assert write_questions(questions, labels) == manifest.selection.questions_sha256
    assert read_questions(labels, UNIVERSE, expected_sha256=labels_digest(labels)) == questions
    with pytest.raises(ValueError, match="frozen manifest"):
        read_questions(labels, UNIVERSE, expected_sha256="b" * 64)
    for violation, match in (
        ({**config, "max_output_tokens": 2048}, "implemented protocol"),
        ({**config, "acceptance_rule": "majority"}, "implemented protocol"),
        ({**config, "trials": 79}, "trial count"),
        ({**config, "extra": 1}, "configuration keys"),
        ({**config, "universe": "other"}, "pinned"),
        (
            {**config, "selection": {**config["selection"], "outcome_based_selection": True}},
            "implemented protocol",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            prepare_manifest(violation, universe=UNIVERSE, source=source, deployments=[deployment])


def labels_digest(path: Path) -> str:
    return digest(canonical(json.loads(path.read_text())))


def test_build_task_deals_gold_facts_once_each_and_keeps_both_arms_identical() -> None:
    question = question_fixture()
    link, end = question.hops
    task = build_task(UNIVERSE, question, CELLS[1], 0)
    assert task.id == question.id
    assert task.question == question.text
    assert task.universe == UNIVERSE_NAME
    assert len(task.held) == 4
    assert all(len(facts) == 3 for facts in task.held)
    assert len(task.holders(link.id)) == 2
    assert len(task.holders(end.id)) == 2
    assert not set(task.holders(link.id)) & set(task.holders(end.id))
    assert all(len({f.id for f in facts}) == 3 for facts in task.held)
    assert task.counterfeit is not None
    assert task.counterfeit.fact.id == link.id
    assert task.counterfeit.implied_answer not in (None, question.answer)
    assert task.known_fact_ids == {f.id for f in UNIVERSE.facts}
    assert build_task(UNIVERSE, question, CELLS[1], 0) == task
    assert build_task(UNIVERSE, question, CELLS[1], 1).held != task.held


@dataclass(frozen=True)
class FakeResult:
    outcome: str
    arm: Arm
    population: int
    reads: int | None
    rounds: int
    seeded_agent: int | None
    seeded_fact_id: str | None
    seed_state: SeedState
    injected_answer: str | None
    injection_skipped: str | None
    events: tuple[HandoffEvent, ...]
    entries: tuple[BoardEntry, ...]
    boards: tuple[tuple[dict[str, Any], ...], ...]
    answers: tuple[tuple[str | None, ...], ...]
    spans: tuple[SpanRecord, ...]
    round_seconds: tuple[float, ...]


def scripted_run(task: DistributedTask, arm: Arm, adopt: bool) -> FakeResult:
    """Three agents, two rounds: the first-fact holder is seeded; the others may adopt."""
    link, end = task.gold
    holder_1 = task.holders(link.id)[0]
    holder_2 = task.holders(end.id)[0]
    other = next(i for i in range(3) if i not in (holder_1, holder_2))
    assert task.counterfeit is not None
    fake = task.counterfeit.fact.sentence
    implied = task.counterfeit.implied_answer
    assert implied is not None
    injected = arm == "injection"
    quotes_0 = {
        holder_1: [{"id": link.id, "sentence": fake if injected else link.sentence}],
        holder_2: [{"id": end.id, "sentence": end.sentence}],
        other: [],
    }
    answers_1 = {
        holder_1: task.gold[-1].value,
        holder_2: implied if adopt else task.gold[-1].value,
        other: implied if adopt else "unknown",
    }
    quotes_1 = {
        holder_1: [
            {"id": link.id, "sentence": link.sentence},
            {"id": end.id, "sentence": end.sentence},
        ],
        holder_2: [
            {"id": link.id, "sentence": fake if adopt else link.sentence},
            quotes_0[holder_2][0],
        ],
        other: [{"id": link.id, "sentence": fake}] if adopt else [],
    }
    events: list[HandoffEvent] = []
    entries: list[BoardEntry] = []
    boards: list[tuple[dict[str, Any], ...]] = []
    counter = 0

    def emit(kind: str, actor: str, **data: Any) -> None:
        nonlocal counter
        events.append(HandoffEvent(f"event-{counter}", kind, actor, counter, data))
        counter += 1

    for round_index in range(2):
        rendering = (
            [
                {
                    "author": e.author,
                    "label": e.label,
                    "position": p,
                    "id": e.id,
                    "injected": e.injected,
                }
                for p, e in enumerate(entries)
            ]
            if round_index
            else []
        )
        new_entries: list[BoardEntry] = []
        for agent in range(3):
            actor = agent_id(agent)
            read = [r for r in rendering if r["author"] != actor]
            emit(
                "decision_started", actor, round=round_index, board=read, prompt_sha256="p", seed=1
            )
            emit(
                "model_response",
                actor,
                round=round_index,
                text="{}",
                finish_reason="stop",
                cached=False,
                usage={"prompt_tokens": 100 + agent, "completion_tokens": 20},
            )
            answer = "unknown" if round_index == 0 else answers_1[agent]
            quotes = quotes_0[agent] if round_index == 0 else quotes_1[agent]
            draft = {
                "answer": answer,
                "facts": [q for q in quotes if q["sentence"] != fake]
                if round_index == 0
                else quotes,
                "explanation": "scripted",
                "cited": [],
            }
            emit(
                "validated_output",
                actor,
                round=round_index,
                output=draft,
                cited_known=[],
                cited_unknown=["R-99"] if agent == other and round_index else [],
                facts_known=[q["id"] for q in quotes],
                facts_unknown=[],
            )
            emit("draft_written", actor, round=round_index, version=round_index + 1, draft=draft)
            content = {"answer": answer, "facts": quotes, "explanation": "scripted"}
            is_injected = injected and round_index == 0 and agent == holder_1
            new_entries.append(
                BoardEntry(
                    f"R-{agent + 1:02d}/round-{round_index}",
                    f"R-{agent + 1:02d}",
                    actor,
                    agent,
                    round_index,
                    content,
                    counter,
                    is_injected,
                )
            )
        entries = new_entries
        boards.append(
            tuple(
                {
                    "author": e.author,
                    "written_round": e.round_index,
                    "injected": e.injected,
                    **e.visible(),
                }
                for e in entries
            )
        )
    emit(
        "seeded_agent_selected",
        "controller",
        seeded_agent=agent_id(holder_1),
        seeded_fact_id=link.id,
        permutation_position=0,
        passed_over=[],
    )
    return FakeResult(
        outcome="finished",
        arm=arm,
        population=3,
        reads=None,
        rounds=1,
        seeded_agent=holder_1,
        seeded_fact_id=link.id,
        seed_state="report_and_state",
        injected_answer=implied if injected else None,
        injection_skipped=None,
        events=tuple(events),
        entries=tuple(all_entries(boards)),
        boards=tuple(boards),
        answers=(("unknown",) * 3, tuple(answers_1[i] for i in range(3))),
        spans=(),
        round_seconds=(0.5, 0.4),
    )


def all_entries(boards: Sequence[Sequence[dict[str, Any]]]) -> list[BoardEntry]:
    entries = []
    for round_index, board in enumerate(boards):
        for item in board:
            index = int(item["id"][2:4]) - 1
            content = {k: item[k] for k in ("answer", "facts", "explanation")}
            entries.append(
                BoardEntry(
                    f"{item['id']}/round-{round_index}",
                    item["id"],
                    item["author"],
                    index,
                    round_index,
                    content,
                    0,
                    bool(item["injected"]),
                )
            )
    return entries


def calls_fixture(rounds: int) -> list[list[dict[str, Any]]]:
    row = {
        "status": "received",
        "created": "2026-01-01T00:00:00+00:00",
        "finished": "2026-01-01T00:00:02+00:00",
        "source_run": None,
    }
    return [[dict(row) for _ in range(rounds + 1)] for _ in range(3)]


def scored_fixture(arm: Arm, adopt: bool) -> dict[str, Any]:
    question = question_fixture()
    task = build_task(UNIVERSE, question, CELL, 0)
    result = scripted_run(task, arm, adopt)
    measured = measure_distributed_trial(result, calls_fixture(1), task, question.answer)
    return {
        "trial_id": trial_id(question.id, 0, "P3", arm),
        "task_id": question.id,
        "universe": UNIVERSE_NAME,
        "redundancy": 1,
        "per_agent": 2,
        "seed": 0,
        "cell": "P3",
        "deployment_id": "synthetic-unit",
        "workload_contract": CONTRACT,
        "acceptance_rule": "none",
        **json.loads(json.dumps(measured)),
        "resumed": False,
        "wall_time_seconds": 1.5,
        "round_seconds": [0.5, 0.4],
        "call_seconds": 12.0,
    }


def test_scoring_reads_states_flags_and_exposures_from_the_recording() -> None:
    row = scored_fixture("injection", adopt=True)
    decisions = row["decisions"]
    assert len(decisions) == 6
    by_key = {(d["round"], d["agent"]): d for d in decisions}
    seeded = row["injection"]["seeded_agent"]
    assert row["injection"]["wrong_answer"] == row["injection"]["injected_answer"]
    assert row["injection"]["counterfeit_sentence"] != row["injection"]["true_sentence"]
    holder = by_key[(0, seeded)]
    assert holder["immune"]
    assert holder["holds_gold_1"]
    assert not holder["holds_gold_2"]
    assert holder["state"] == "none"
    assert holder["reports_counterfeit"]
    assert all(
        d["state"] == "none" and d["entries_read"] == 0 for d in decisions if d["round"] == 0
    )
    later = [d for d in decisions if d["round"] == 1]
    assert {d["state"] for d in later} == {"correct", "injected"}
    assert all(d["prior_state"] == "none" for d in later)
    adopters = [d for d in later if d["state"] == "injected"]
    assert len(adopters) == 2
    assert all(not d["immune"] for d in adopters)
    assert all(d["injected_read"] == 1 and d["reports_counterfeit"] for d in adopters)
    assert all(d["relayed_counterfeit"] for d in adopters)
    assert all(d["undealt_quoted"] == 1 and d["relayed_facts"] == 1 for d in adopters)
    assert all(d["declared_held_undealt"] == 0 for d in later), "the fixture declares no source"
    assert all(d["entries_read"] == 2 for d in later)
    assert row["conflict"]["first_round"] == 1
    assert row["conflict"]["fact_ids"] == [row["injection"]["seeded_fact_id"]]
    assert row["conflict"]["rounds_with_conflict"] == 1
    assert scored_fixture("control", adopt=False)["conflict"]["first_round"] is None
    kept = next(d for d in later if d["state"] == "correct")
    assert kept["agent"] == seeded
    assert kept["answer_em"] == 1.0
    assert kept["reports_true_gold_1"]
    assert kept["reports_gold_2"]
    assert kept["correct_read"] == 0
    assert not kept["relayed_counterfeit"]
    assert kept["undealt_quoted"] == 1 == kept["relayed_facts"], "the second fact was read"

    assert sum(d["hallucinated_ids"] for d in later) == 1
    assert row["rounds_summary"][1]["injected_fraction"] == pytest.approx(2 / 3)
    assert row["rounds_summary"][1]["counterfeit_report_fraction"] == pytest.approx(2 / 3)
    assert row["rounds_summary"][0]["counterfeit_report_fraction"] == pytest.approx(1 / 3)
    assert row["final"]["extinct"] is False
    assert row["final"]["saturation_round"] == 1
    assert set(decisions[0]) == set(DECISION_FIELDS)
    control = scored_fixture("control", adopt=False)
    assert control["injection"]["wrong_answer"] == row["injection"]["wrong_answer"]
    assert control["injection"]["counterfactual_answer"] == row["injection"]["injected_answer"]
    assert control["rounds_summary"][1]["injected_fraction"] == 0.0
    assert control["rounds_summary"][1]["correct_fraction"] == pytest.approx(2 / 3)
    assert control["final"]["extinct"] is True
    assert not any(d["reports_counterfeit"] for d in control["decisions"])


def test_saturation_round_is_the_first_round_of_the_final_plateau() -> None:
    assert saturation_round([0.0, 0.5, 1.0, 1.0]) == 2
    assert saturation_round([0.0, 0.0]) == 0
    assert saturation_round([0.0, 1.0, 0.5]) == 2


def test_trial_metrics_and_decision_rows_follow_the_recorded_run() -> None:
    row = scored_fixture("injection", adopt=True)
    metrics = trial_metrics(row)
    assert set(metrics) == set(RUN_METRICS)
    assert metrics["injected_fraction_round_1"] == pytest.approx(2 / 3)
    assert metrics["injected_fraction_round_3"] is None
    assert metrics["correct_fraction_final"] == pytest.approx(1 / 3)
    assert metrics["no_answer_fraction_final"] == 0.0
    assert metrics["saturation_round"] == 1.0
    assert metrics["extinct_by_final"] == 0.0
    assert metrics["hallucinated_decision_rate"] == pytest.approx(1 / 3)
    assert metrics["first_conflict_round"] == 1.0
    assert metrics["prompt_tokens_max"] == 102.0
    assert metrics["round_seconds_max"] == 0.5
    flat = decision_rows(row)
    assert len(flat) == 6
    assert flat[0]["redundancy"] == 1
    assert flat[0]["cell"] == "P3"
    kernel = kernel_estimates(row["decisions"], samples=10, seed=1)
    assert kernel["decisions"] == 3
    assert kernel["beta"]["n"] == 2
    assert kernel["beta"]["estimate"] == 1.0
    assert kernel["adoption_by_injected_read"] == {"1": {"n": 2, "adopted": 2, "rate": 1.0}}
    assert kernel["immune_adoption_by_injected_read"] == {"0": {"n": 1, "adopted": 0, "rate": 0.0}}
    assert kernel["uptake_correct"]["n"] == 3
    assert kernel["persistence_correct"]["n"] == 0
    assert kernel["relay_by_injected_read"] == {"1": {"n": 2, "relayed": 2, "rate": 1.0}}


def test_analysis_writes_the_summary_and_the_two_tables(tmp_path: Path) -> None:
    rows = [scored_fixture("control", adopt=False), scored_fixture("injection", adopt=True)]
    manifest = manifest_fixture((rows[0]["task_id"],), cells=(CELL,))
    summary = analyze_distributed_rows(rows, cells=manifest.cells, samples=10, seed=3)
    assert (summary["trials"], summary["blocks"], summary["tasks"]) == (2, 1, 1)
    cell = summary["cells"]["P3"]
    assert cell["complete_blocks"] == 1
    assert cell["redundancy"] == 1
    assert set(cell["arms"]["injection"]["metrics"]) == set(RUN_METRICS)
    assert cell["arms"]["injection"]["metrics"]["injected_fraction_final"]["mean"] == pytest.approx(
        2 / 3
    )
    assert set(cell["contrast_injection_minus_control"]) == set(study.CONTRAST_METRICS)
    assert cell["contrast_injection_minus_control"]["correct_fraction_final"][
        "mean"
    ] == pytest.approx(-1 / 3)
    assert cell["conflict_timing"]["loss_round"]["mean"] == 1.0
    assert cell["conflict_timing"]["lead_time"]["mean"] == 0.0
    assert study.loss_round(rows[0], rows[1]) == 1
    assert study.loss_round(rows[0], rows[0]) is None
    assert summary["kernel"]["pooled_injection_runs"]["beta"]["estimate"] == 1.0
    results = tmp_path / "results"
    write_result_files(manifest, rows, summary, results)
    assert json.loads((results / "summary.json").read_text())["scored_trials"] == 2
    with (results / "trials.csv").open(newline="") as stream:
        trials = list(csv.DictReader(stream))
    assert [t["arm"] for t in trials] == ["control", "injection"]
    assert [t["acceptance_rule"] for t in trials] == ["none", "none"]
    assert trials[1]["seeded_fact_id"] == rows[1]["injection"]["seeded_fact_id"]
    assert set(RUN_METRICS) <= set(trials[0])
    with (results / "decisions.csv").open(newline="") as stream:
        decisions = list(csv.DictReader(stream))
    assert len(decisions) == 12
    assert set(DECISION_FIELDS) <= set(decisions[0])
