"""Check effort isolation, fresh repeat identities and grouping."""

from dataclasses import replace

from evaluation.attribution import AttributionCase, Step, make_request
from evaluation.effort import EFFORTS, EffortJob, summarize
from evaluation.output_budget import BudgetJob
from evaluation.output_budget import summarize as summarize_budget
from evaluation.pilot import METRICS, Job


def example() -> AttributionCase:
    return AttributionCase(
        "a",
        "group-a",
        "Algorithm-Generated",
        "Question",
        (Step("worker", "worker", "A step."),),
        "worker",
        0,
        "abc",
    )


def test_effort_is_the_only_changed_request_parameter() -> None:
    case = example()
    baseline = make_request(case, "gpt-6-astra")
    old = Job(case, baseline, 0)
    for effort in EFFORTS:
        changed = replace(baseline, reasoning=effort)
        body = changed.body()
        assert body.pop("reasoning") == {"effort": effort}
        previous = baseline.body()
        previous.pop("reasoning")
        assert body == previous
        assert EffortJob(case, changed, 0).identity != old.identity
        assert EffortJob(case, changed, 0).identity != EffortJob(case, changed, 1).identity


def test_effort_summary_retains_one_denominator_per_level() -> None:
    rows = []
    for stratum in ("Algorithm-Generated", "Hand-Crafted"):
        for task in range(3):
            for effort in ("medium", *EFFORTS):
                for replicate in range(10):
                    correct = effort == "max" or task != 0
                    rows.append(
                        {
                            "case": f"{stratum}/{task}",
                            "stratum": stratum,
                            "effort": effort,
                            "replicate": replicate,
                            "agent": "worker",
                            "step": 0 if correct else 1,
                            **dict.fromkeys(METRICS, correct),
                            "valid": True,
                            "elapsed_seconds": None,
                        }
                    )
    report = summarize(rows, {"bootstrap_seed": 1, "bootstrap_samples": 20})
    assert report["question_groups"] == 6
    totals = report["totals"]
    assert isinstance(totals, list)
    assert all(row["requests"] == 60 for row in totals)
    assert next(row for row in totals if row["effort"] == "max")["exact_joint_matches"] == 60


def test_larger_output_budget_preserves_all_other_request_parameters() -> None:
    case = example()
    request = replace(make_request(case, "gpt-6-astra"), reasoning="max")
    old = EffortJob(case, request, 0)
    new = BudgetJob(case, replace(request, max_output_tokens=8192), 0)
    previous, current = old.request.body(), new.request.body()
    assert previous.pop("max_output_tokens") == 4096
    assert current.pop("max_output_tokens") == 8192
    assert previous == current
    assert old.identity != new.identity


def test_completing_capped_calls_does_not_automatically_make_them_correct() -> None:
    rows = []
    for stratum in ("Algorithm-Generated", "Hand-Crafted"):
        for task in range(3):
            for cap in (4096, 8192):
                for rep in range(10):
                    wrong_task = stratum == "Algorithm-Generated" and task == 0
                    valid = not (wrong_task and cap == 4096 and rep >= 8)
                    rows.append(
                        {
                            "case": f"{stratum}/{task}",
                            "stratum": stratum,
                            "output_cap": cap,
                            **dict.fromkeys(METRICS, not wrong_task),
                            "valid": valid,
                        }
                    )
    report = summarize_budget(rows)
    totals = report["totals"]
    assert isinstance(totals, list)
    assert [row["valid"] for row in totals] == [58, 60]
    assert [row["exact_joint_matches"] for row in totals] == [50, 50]
