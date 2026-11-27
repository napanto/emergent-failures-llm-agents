"""Check that cached duplication cannot manufacture statistical precision."""

from typing import Any

from evaluation.pilot import METRICS, MODELS, summarize


def test_duplicate_repetitions_do_not_narrow_question_level_intervals() -> None:
    rows: list[dict[str, Any]] = []
    for stratum in ("Algorithm-Generated", "Hand-Crafted"):
        for i in range(3):
            for model in MODELS:
                correct = model == MODELS[1] or i == 0
                rows.append(
                    {
                        "case": f"{stratum}/{i}",
                        "stratum": stratum,
                        "model": model,
                        "agent": "agent",
                        "step": 1 if correct else 10,
                        **dict.fromkeys(METRICS, correct),
                        "valid": True,
                    }
                )
    config = {"bootstrap_seed": 5, "bootstrap_samples": 100}
    once = summarize(rows, config)
    duplicated = summarize(rows * 10, config)
    assert once["independent_question_groups"] == 6
    assert duplicated["independent_question_groups"] == 6
    assert once["estimates"] == duplicated["estimates"]
