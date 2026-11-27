"""Compute the descriptive estimates of E051 from the per-run tables in ``results/``.

Reads ``runs_main.csv`` (main collection, open-weight model, 183 questions),
``runs_terra.csv`` (gpt-6.1-terra in every role, 73 held-out questions) and
``runs_earlier.csv`` (two earlier collections of the team and one of the single
agent), and writes ``summary.json`` next to them. The estimators and their seeds
are those of :mod:`evaluation.web_team_study`. Usage::

    uv run python experiments/e051-web-research-team/analysis/estimates.py \
        --results experiments/e051-web-research-team/results

With ``--check`` the program writes nothing and compares its output with the
``summary.json`` already in ``--results``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from evaluation import web_team_study as wt


def accuracy_block(runs: Sequence[wt.Run]) -> dict[str, Any]:
    """Accuracy of both systems and their paired difference on a set of runs."""
    return {
        "team_minus_single_agent": wt.accuracy_difference(runs).as_dict(),
        "team_accuracy": wt.mean_accuracy(runs, wt.TEAM),
        "single_agent_accuracy": wt.mean_accuracy(runs, wt.SINGLE_AGENT),
    }


def decisive_block(runs: Sequence[wt.Run]) -> dict[str, Any]:
    """The two decisive-part differences on a set of runs, as plain mappings."""
    result = wt.decisive_part(runs)
    return {
        key: value.as_dict() if isinstance(value, wt.Estimate) else value
        for key, value in result.items()
    }


def summarise(results: Path) -> dict[str, Any]:
    """Return the summary of the three per-run tables in ``results``."""
    main = wt.read_runs(results / "runs_main.csv")
    terra = wt.read_runs(results / "runs_terra.csv")
    earlier = wt.read_runs(results / "runs_earlier.csv")
    sets = {"all": main} | {name: wt.subset(main, name) for name in wt.QUESTION_SETS}
    team_wrong_returned = [
        r for r in main if r.system == wt.TEAM and not r.correct and r.decisive_part_returned
    ]
    return {
        "bootstrap": {
            "resamples": wt.RESAMPLES,
            "seed_accuracy_tokens_decisive_part": wt.SEED_MAIN,
            "seed_error_classes": wt.SEED_ERROR_CLASSES,
            "unit": "question",
        },
        "main_collection": {
            "model": "Qwen3.6-35B-A3B",
            "reasoning": "off",
            "counts": dict(wt.check_pairs(main)),
            "accuracy": {name: accuracy_block(runs) for name, runs in sets.items()},
            "token_ratio": {name: wt.token_ratio(runs).as_dict() for name, runs in sets.items()},
            "decisive_part": {name: decisive_block(runs) for name, runs in sets.items()},
            "error_classes": {system: wt.error_classes(main, system) for system in wt.SYSTEMS},
            "team_wrong_runs_with_part_returned": {
                "runs": len(team_wrong_returned),
                "reports_read": sum(1 for r in team_wrong_returned if r.reports_read),
                "reports_not_read": sum(1 for r in team_wrong_returned if not r.reports_read),
            },
        },
        "terra_collection": {
            "model": "gpt-6.1-terra",
            "reasoning": "on, effort medium",
            "counts": dict(wt.check_pairs(terra)),
            "accuracy": accuracy_block(terra),
            "token_ratio": wt.token_ratio(terra).as_dict(),
        },
        "earlier_collections": {
            "model": "Qwen3.6-35B-A3B",
            "reasoning": "off",
            "error_classes": {system: wt.error_classes(earlier, system) for system in wt.SYSTEMS},
        },
    }


def render(summary: dict[str, Any]) -> str:
    """Serialise the summary as indented JSON with a final newline."""
    return json.dumps(summary, indent=1, sort_keys=False) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Write or check ``summary.json``.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).

    Returns:
        0 on success, 1 when ``--check`` finds a difference.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    text = render(summarise(args.results))
    target = args.results / "summary.json"
    if args.check:
        same = target.read_text(encoding="utf-8") == text
        print(f"{target}: {'identical' if same else 'DIFFERENT'}")
        return 0 if same else 1
    target.write_text(text, encoding="utf-8")
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
