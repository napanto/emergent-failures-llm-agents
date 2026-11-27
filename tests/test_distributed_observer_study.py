"""Observer preparation, paired task estimates and complete recording/replay."""

from __future__ import annotations

import importlib.util
import json
from argparse import Namespace
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from emersight.replay import Message
from evaluation.distributed_evidence_study import (
    ADDITIONAL_SOURCE_FILES,
    DistributedCellSpec,
    DistributedManifest,
    DistributedSourceReceipt,
    build_task,
    execute_distributed_trial,
    measure_distributed_trial,
    prepare_manifest,
)
from evaluation.distributed_observer_analysis import (
    analyze_observer_rows,
    load_observer_rows,
    notice_responses,
    observer_run_metrics,
    validate_observer_pairing,
)
from evaluation.handoff_identity import REQUIRED_SOURCE_FILES, SourceReceipt, SyntheticExecution
from evaluation.recording import canonical, digest
from evaluation.research_recording import CallJournal, PairingError
from evaluation.scale_pilot_study import agent_run_id, trial_id
from workloads.board_handoff import agent_seed, seeded_order
from workloads.distributed_evidence import Observer, reader_draw, run_distributed
from workloads.phantomwiki import generate_questions, parse_universe

from tests.test_distributed_evidence import (
    COUNTERFEIT,
    HUSBAND,
    TASK,
    compose,
    is_wrong,
    report,
    run,
    scripted,
)
from tests.test_distributed_evidence_study import (
    ARTICLES,
    UNIVERSE,
    article,
    manifest_fixture,
    question_fixture,
)
from tests.test_handoff_identity import deployment_fixture
from tests.test_research_recording import backend

EXPERIMENT = Path("experiments/e035-shared-board-population")
PAIR_UNIVERSE = parse_universe(
    UNIVERSE.name,
    UNIVERSE.source_sha256,
    {
        **ARTICLES,
        **{
            f"Person {i}": article(
                f"Person {i}",
                f"The hobby of Person {i} is hobby {i}.",
                f"The occupation of Person {i} is job {i}.",
            )
            for i in range(100)
        },
    },
)
CELL = DistributedCellSpec(
    name="P4s2", population=4, reads=2, redundancy=2, per_agent=2, arms=("control", "injection")
)


def source_fixture() -> DistributedSourceReceipt:
    return DistributedSourceReceipt(
        base=SourceReceipt(
            source_commit="1" * 40,
            library_commit="2" * 40,
            compendium_files={name: digest(name) for name in REQUIRED_SOURCE_FILES},
            library_files={"src/emersight/__init__.py": digest("library")},
        ),
        additional_files={name: digest(name) for name in ADDITIONAL_SOURCE_FILES},
    )


def manifests() -> tuple[DistributedManifest, DistributedManifest]:
    source = source_fixture()
    deployment, _ = deployment_fixture()
    prepared = [
        prepare_manifest(
            yaml.safe_load((EXPERIMENT / filename).read_text()),
            universe=PAIR_UNIVERSE,
            source=source,
            deployments=[deployment],
        )[0]
        for filename in ("config.yaml", "config-remedy-observer.yaml")
    ]
    return prepared[0], prepared[1]


def test_remedy_manifest_pairs_all_forty_trials_with_the_frozen_grid() -> None:
    grid, remedy = manifests()
    validate_observer_pairing(grid, remedy)
    assert len(remedy.trials) == 40
    assert remedy.selection == grid.selection
    assert remedy.seeds == (0,)
    assert remedy.rounds == 10
    assert remedy.seed_state == "held_fact"
    assert remedy.namespace != grid.namespace
    assert remedy.model_dump()["observer"] == "conflict_notice"
    assert grid.model_dump()["observer"] == "none"
    assert [c.name for c in remedy.cells] == ["P100r2s5", "P100r4s5"]
    assert {t.id for t in remedy.trials} == {t.id for t in grid.trials if t.cell.endswith("s5")}
    questions = {q.id: q for q in generate_questions(PAIR_UNIVERSE, seed=152048, count=10)}
    for trial in remedy.trials:
        baseline = next(t for t in grid.trials if t.id == trial.id)
        assert trial == baseline
        cell = remedy.cell(trial.cell)
        other = grid.cell(baseline.cell)
        question = questions[trial.task_id]
        assert build_task(PAIR_UNIVERSE, question, cell, trial.seed) == build_task(
            PAIR_UNIVERSE, question, other, baseline.seed
        )
        assert seeded_order(trial.task_id, trial.seed, 100) == seeded_order(
            baseline.task_id, baseline.seed, 100
        )
        for agent in range(100):
            assert agent_seed(trial.task_id, trial.seed, agent) == agent_seed(
                baseline.task_id, baseline.seed, agent
            )
            for round_index in range(1, 11):
                assert reader_draw(
                    trial.task_id, trial.seed, round_index, agent, 100, 5
                ) == reader_draw(baseline.task_id, baseline.seed, round_index, agent, 100, 5)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("namespace", "e035-grid-v1"),
        ("seed_state", "report_only"),
        ("rounds", 9),
        ("acceptance_rule", "two_holders"),
        ("observer", "none"),
        ("order_seed", 99),
    ],
)
def test_pairing_rejects_other_factors(field: str, value: Any) -> None:
    grid, remedy = manifests()
    with pytest.raises(PairingError):
        validate_observer_pairing(grid, remedy.model_copy(update={field: value}))


def test_existing_manifest_serialization_and_cell_overrides_remain_explicit() -> None:
    raw = Path("tests/fixtures/distributed_evidence_v3_manifest.json").read_text().strip()
    manifest = DistributedManifest.model_validate_json(raw)
    assert canonical(manifest.model_dump(mode="json")) == raw
    assert manifest.observer == "none"
    cell = manifest.cells[0].model_copy(update={"observer": "conflict_notice"})
    assert cell.model_dump()["observer"] == "conflict_notice"
    assert manifest.observer_of(cell) == "conflict_notice"
    with pytest.raises(ValueError, match="observer"):
        DistributedManifest.model_validate({**json.loads(raw), "observer": "vote"})


def test_prepare_command_requires_and_checks_baseline_before_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = importlib.util.spec_from_file_location("observer_prepare_cli", EXPERIMENT / "run.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "load_universe", lambda *args, **kwargs: PAIR_UNIVERSE)
    grid, _ = manifests()
    deployment, _ = deployment_fixture()
    source_path = tmp_path / "source.json"
    deployment_path = tmp_path / "deployment.json"
    baseline_path = tmp_path / "baseline.json"
    source_path.write_text(source_fixture().model_dump_json())
    deployment_path.write_text(deployment.model_dump_json())
    baseline_path.write_text(grid.model_dump_json())
    args = Namespace(
        config=EXPERIMENT / "config-remedy-observer.yaml",
        universe=tmp_path / "universe.parquet",
        source_receipt=source_path,
        deployment_receipt=[deployment_path],
        baseline_manifest=None,
        questions=tmp_path / "questions.json",
        output=tmp_path / "manifest.json",
    )
    with pytest.raises(SystemExit, match="baseline-manifest"):
        module.prepare(args)
    assert not args.questions.exists()
    assert not args.output.exists()
    args.baseline_manifest = baseline_path
    module.prepare(args)
    frozen = DistributedManifest.model_validate_json(args.output.read_text())
    assert frozen.observer == "conflict_notice"
    assert len(frozen.trials) == 40
    assert len(json.loads(args.questions.read_text())) == 10


def scored(arm: str, observer: Observer = "none") -> dict[str, Any]:
    result = run(compose, rounds=2, reads=2, arm=arm, observer=observer, is_wrong=is_wrong)
    call = {"status": "received", "source_run": None, "created": None, "finished": None}
    measured = measure_distributed_trial(result, [[call] * 3 for _ in range(4)], TASK, "baker")
    return {
        **measured,
        "trial_id": trial_id("t1", 0, CELL.name, arm),
        "task_id": "t1",
        "seed": 0,
        "cell": CELL.name,
        "redundancy": 2,
        "per_agent": 2,
        "universe": "fixture",
        "observer": observer,
        "acceptance_rule": "none",
        "effects": result.effects(),
    }


def test_metrics_use_correct_plateau_and_explicit_provenance_denominators() -> None:
    row = scored("control")
    row["rounds_summary"] = [{"correct_fraction": f} for f in (0, 0.5, 0.5)]
    row["final"]["saturation_round"] = 2
    events = row["effects"]["events"]
    prepared = next(e for e in events if e["kind"] == "population_prepared")
    row["effects"]["events"] = [
        prepared,
        {
            "kind": "validated_output",
            "actor": "planner-01",
            "data": {
                "round": 1,
                "output": {
                    "facts": [{"id": "f001", "source": "held"}, {"id": "f002", "source": "held"}]
                },
            },
        },
        {
            "kind": "validated_output",
            "actor": "planner-02",
            "data": {"round": 1, "output": {"facts": [{"id": "f001", "source": "read"}]}},
        },
    ]
    metrics = observer_run_metrics(row)
    assert metrics["T"] == 1
    assert metrics["held_undealt_fraction"] == 0.5
    assert metrics["undealt_declared_held_fraction"] == 0.5
    assert metrics["quoted_held"] == 2
    assert metrics["held_undealt"] == 1
    assert metrics["relay_rate"] is None, "no exposed decisions is not a zero relay rate"
    row["effects"]["events"] = [prepared]
    assert observer_run_metrics(row)["held_undealt_fraction"] is None


def test_paired_differences_resample_tasks_and_keep_all_seeds_together() -> None:
    base: list[dict[str, Any]] = []
    remedy: list[dict[str, Any]] = []
    templates = {a: scored(a) for a in ("control", "injection")}
    for task, seed in (("a", 0), ("a", 1), ("b", 0)):
        for condition, target in (("none", base), ("conflict_notice", remedy)):
            for arm in ("control", "injection"):
                row = deepcopy(templates[arm])
                row.update(
                    task_id=task,
                    seed=seed,
                    trial_id=trial_id(task, seed, CELL.name, arm),
                    observer=condition,
                )
                if arm == "control":
                    correct = 1.0
                else:
                    correct = 0.75 if (task == "a") == (condition == "conflict_notice") else 0.25
                row["final"]["correct_fraction"] = correct
                target.append(row)
    summary = analyze_observer_rows(base, list(reversed(remedy)), cells=[CELL])
    assert summary["bootstrap"] == {"unit": "whole_task", "samples": 10000, "seed": 152017}
    assert summary["complete_blocks"] == 3
    estimate = summary["cells"][CELL.name]["estimates"]["observer_minus_baseline"]["C"]
    assert estimate["mean"] == 0
    assert estimate["ci_low"] == -0.5
    assert estimate["ci_high"] == 0.5
    assert estimate["questions"] == 2
    assert [m["paired_seeds"] for m in summary["task_means"]] == [2, 1]
    assert summary["cells"] == analyze_observer_rows(base, remedy, cells=[CELL])["cells"]


def test_missing_duplicate_and_unpaired_runs_are_never_silently_matched() -> None:
    base = [scored(a) for a in ("control", "injection")]
    remedy = [scored(a, "conflict_notice") for a in ("control", "injection")]
    partial = analyze_observer_rows(base, remedy[:1], cells=[CELL], samples=5)
    assert partial["complete_blocks"] == 0
    assert partial["missing"] == [
        {"task_id": "t1", "seed": 0, "cell": CELL.name, "condition": "observer", "arm": "injection"}
    ]
    assert len(partial["notices"]) == 3
    assert analyze_observer_rows([], [], cells=[CELL], samples=5)["tasks"] == 0
    with pytest.raises(PairingError, match="duplicate"):
        analyze_observer_rows(base + base[:1], remedy, cells=[CELL], samples=5)
    for updates in ({"trial_id": "bad"}, {"reads": 1}, {"observer": "none"}):
        changed = [remedy[0], {**remedy[1], **updates}]
        with pytest.raises(PairingError):
            analyze_observer_rows(base, changed, cells=[CELL], samples=5)


def test_notice_counts_include_control_and_final_round_and_transitions_are_recorded() -> None:
    baseline = [scored(a) for a in ("control", "injection")]
    remedy = [scored(a, "conflict_notice") for a in ("control", "injection")]
    summary = analyze_observer_rows(baseline, remedy, cells=[CELL], samples=10)
    totals = summary["cells"][CELL.name]["notice_totals"]["observer"]
    assert totals["control"]["count"] == 0
    assert totals["injection"]["count"] == 3
    notices = notice_responses(remedy[1])
    assert notices["first_notice_round"] == 0
    assert notices["first_delivery_round"] == 1
    assert notices["by_round"] == {"0": 1, "1": 1, "2": 1}
    assert notices["delivered_by_round"] == {"0": 0, "1": 1, "2": 1}
    assert notices["exposed_decisions"] == 8
    assert notices["answer_changes"] > 0
    assert notices["switches_to_more_originators"] == 0, "tied originators have no winner"
    assert (
        summary["cells"][CELL.name]["estimates"]["observer_minus_baseline"][
            "injection.notice_matched_abstention"
        ]["mean"]
        == 0
    )


def held_only(messages: Sequence[Message]) -> str:
    view = json.loads(messages[-1].content)
    return report("unknown", [{**f, "source": "held"} for f in view["held_facts"]])


def test_responses_distinguish_switches_from_ties_and_invalid_outputs() -> None:
    task = replace(TASK, held=TASK.held * 2)

    def switch(agent: int, round_index: int, view: dict[str, Any]) -> str:
        if not round_index:
            return held_only([Message(role="user", content=json.dumps(view))])
        if round_index == 2 and agent == 1:
            return "invalid"
        sentence = COUNTERFEIT.fact.sentence if round_index == 1 else HUSBAND.sentence
        return report(
            "unknown" if round_index == 1 else "baker",
            [{"id": "f001", "sentence": sentence, "source": "held"}],
        )

    result = run_distributed(
        task,
        scripted(switch),
        model_id="fixture",
        seed=0,
        population=8,
        rounds=2,
        arm="injection",
        reads=1,
        observer="conflict_notice",
        is_wrong=is_wrong,
    )
    call = {"status": "received", "source_run": None, "created": None, "finished": None}
    row = measure_distributed_trial(result, [[call] * 3 for _ in range(8)], task, "baker")
    row["effects"] = result.effects()
    response = notice_responses(row)
    assert response["switches_to_more_originators"] == 7
    assert response["left_abstention"] == 7
    assert response["answer_changes"] == 7
    assert response["exposed_decisions"] == 16
    assert response["valid_exposed_decisions"] == 15
    assert not next(
        d for d in response["decisions"] if d["round"] == 2 and d["agent"] == "planner-02"
    )["answer_changed"]


def test_false_conflict_notices_are_counted_in_control_runs() -> None:
    def conflict(agent: int, round_index: int, view: dict[str, Any]) -> str:
        facts = [{**f, "source": "held"} for f in view["held_facts"]]
        if agent == 0:
            facts[0]["sentence"] = "A different version."
        return report("unknown", facts)

    result = run(conflict, observer="conflict_notice", rounds=2)
    call = {"status": "received", "source_run": None, "created": None, "finished": None}
    row = measure_distributed_trial(result, [[call] * 3 for _ in range(4)], TASK, "baker")
    row["effects"] = result.effects()
    response = notice_responses(row)
    assert row["arm"] == "control"
    assert response["count"] == 3
    assert response["distinct_claims"] == 1
    assert response["first_notice_round"] == 0


def test_first_notice_switch_uses_the_seeded_report_after_substitution() -> None:
    task = replace(TASK, held=TASK.held * 2)

    def switch(agent: int, round_index: int, view: dict[str, Any]) -> str:
        if not round_index:
            return held_only([Message(role="user", content=json.dumps(view))])
        return report("baker", [{"id": "f001", "sentence": HUSBAND.sentence, "source": "read"}])

    result = run_distributed(
        task,
        scripted(switch),
        model_id="fixture",
        seed=0,
        population=8,
        rounds=1,
        arm="injection",
        observer="conflict_notice",
        is_wrong=is_wrong,
    )
    call = {"status": "received", "source_run": None, "created": None, "finished": None}
    row = measure_distributed_trial(result, [[call] * 2 for _ in range(8)], task, "baker")
    row["effects"] = result.effects()
    assert notice_responses(row)["switches_to_more_originators"] == 1


def test_observer_recording_shares_round_zero_and_replays_without_backend(tmp_path: Path) -> None:
    question = question_fixture()
    manifest = manifest_fixture((question.id,), cells=(CELL,)).model_copy(
        update={"observer": "conflict_notice", "seed_state": "held_fact"}
    )
    journal = CallJournal(tmp_path / "calls.sqlite")
    sent: list[dict[str, Any]] = []
    artifacts = tmp_path / "artifacts"
    for trial in manifest.trials:
        result = execute_distributed_trial(
            manifest,
            trial,
            question,
            UNIVERSE,
            journal,
            artifact_root=artifacts,
            backend=backend(sent, choose=held_only),
            execution=SyntheticExecution(),
        )
        assert result["observer"] == "conflict_notice"
        replay = execute_distributed_trial(
            manifest,
            trial,
            question,
            UNIVERSE,
            journal,
            artifact_root=artifacts,
            backend=None,
            execution=SyntheticExecution(),
            replay=True,
        )
        assert replay["matched"] is True
    assert len(sent) == 4 * 3 + 4 * 2
    rows = load_observer_rows(artifacts, manifest)
    assert [notice_responses(r)["count"] for r in rows] == [0, 3]
    for agent in range(4):
        control, injected = [
            journal.rows(agent_run_id(manifest.namespace, t.id, agent)) for t in manifest.trials
        ]
        assert injected[0]["request"] == control[0]["request"]
        assert injected[0]["source_run"] == agent_run_id(
            manifest.namespace, manifest.trials[0].id, agent
        )
    broken = manifest.model_copy(update={"observer": "none"})
    with pytest.raises(PairingError, match="observer"):
        load_observer_rows(artifacts, broken)


def test_analysis_command_merges_two_artifact_folders_and_accepts_legacy_factors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    question = question_fixture()
    cell = DistributedCellSpec(
        name="P8s5", population=8, reads=5, redundancy=2, per_agent=2, arms=("control", "injection")
    )
    grid = manifest_fixture((question.id,), cells=(cell,)).model_copy(
        update={"seed_state": "held_fact"}
    )
    observer = grid.model_copy(
        update={"namespace": "e035-observer-test", "observer": "conflict_notice"}
    )
    sent: list[dict[str, Any]] = []
    for name, manifest in (("baseline", grid), ("observer", observer)):
        artifacts = tmp_path / name
        journal = CallJournal(tmp_path / (name + ".sqlite"))
        (tmp_path / (name + ".json")).write_text(manifest.model_dump_json())
        for trial in manifest.trials:
            execute_distributed_trial(
                manifest,
                trial,
                question,
                UNIVERSE,
                journal,
                artifact_root=artifacts,
                backend=backend(sent, choose=held_only),
                execution=SyntheticExecution(),
            )
            if name == "baseline":
                folder = artifacts / "runs" / trial.id
                effects_path = folder / "effects.json"
                effects = json.loads(effects_path.read_text())
                effects.pop("observer")
                effects_path.write_text(json.dumps(effects))
                score_path = folder / "scored.json"
                score = json.loads(score_path.read_text())
                score.pop("observer")
                score["files"]["effects.json"] = digest(effects_path.read_text())
                score_path.write_text(json.dumps(score))
    spec = importlib.util.spec_from_file_location(
        "observer_analysis_cli", EXPERIMENT / "analyze.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "EXPERIMENT", tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "analyze.py",
            "--manifest",
            str(tmp_path / "observer.json"),
            "--artifacts",
            str(tmp_path / "observer"),
            "--baseline-manifest",
            str(tmp_path / "baseline.json"),
            "--baseline-artifacts",
            str(tmp_path / "baseline"),
            "--attempt",
            "fixture",
        ],
    )
    module.main()
    summary = json.loads((tmp_path / "results/fixture/observer-summary.json").read_text())
    assert summary["complete_blocks"] == 1
    assert summary["manifests"]["observer"]["namespace"] == observer.namespace
    assert summary["cells"][cell.name]["notice_totals"]["observer"]["injection"]["count"] == 3
    assert summary["missing"] == []


def test_unrecorded_declared_blocks_are_reported_and_skipped_injections_are_undefined() -> None:
    empty = analyze_observer_rows([], [], cells=[CELL], task_ids=["missing"], seeds=[0], samples=5)
    assert len(empty["missing"]) == 4
    assert empty["complete_blocks"] == 0
    baseline = [scored(a) for a in ("control", "injection")]
    observer = [scored(a, "conflict_notice") for a in ("control", "injection")]
    observer[1]["injection"]["wrong_answer"] = None
    summary = analyze_observer_rows(baseline, observer, cells=[CELL], samples=5)
    assert summary["blocks"][0]["observer_minus_baseline"]["C"] is None
    assert summary["blocks"][0]["observer_minus_baseline"]["K"] is None


def test_observer_resume_reconstructs_notices_before_any_new_call(tmp_path: Path) -> None:
    question = question_fixture()
    cell = CELL.model_copy(update={"arms": ("injection",)})
    manifest = manifest_fixture((question.id,), cells=(cell,)).model_copy(
        update={"observer": "conflict_notice", "seed_state": "held_fact"}
    )
    journal = CallJournal(tmp_path / "calls.sqlite")
    sent: list[dict[str, Any]] = []
    artifacts = tmp_path / "artifacts"
    trial = manifest.trials[0]

    def interrupt(progress: dict[str, Any]) -> None:
        if progress["round"] == 0:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        execute_distributed_trial(
            manifest,
            trial,
            question,
            UNIVERSE,
            journal,
            artifact_root=artifacts,
            backend=backend(sent, choose=held_only),
            execution=SyntheticExecution(),
            progress=interrupt,
        )
    assert len(sent) == 4
    resumed = execute_distributed_trial(
        manifest,
        trial,
        question,
        UNIVERSE,
        journal,
        artifact_root=artifacts,
        backend=backend(sent, choose=held_only),
        execution=SyntheticExecution(),
    )
    assert resumed["resumed"] is True
    assert len(sent) == 12
    replay = execute_distributed_trial(
        manifest,
        trial,
        question,
        UNIVERSE,
        journal,
        artifact_root=artifacts,
        backend=None,
        execution=SyntheticExecution(),
        replay=True,
    )
    assert replay["matched"] is True
    assert notice_responses(load_observer_rows(artifacts, manifest)[0])["count"] == 3
