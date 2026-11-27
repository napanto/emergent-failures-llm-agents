"""Write the data files of Figure 5.3 from ``results/summary.json``.

Every value is copied from the summary of this experiment and rounded once,
from the unrounded value, to the precision that the figures read: three
decimals for differences and shares and for the token ratio of the open-weight
model, two for the token ratio of gpt-6.1-terra. The ``questions`` column of a
row gives the number of questions that enter its estimate. The other columns
are layout values (``plot_row``, ``group``, ``highlighted``). The data of
Figure 5.4, the classes of the wrong runs, are written by
``final_answer_class.py count``. Usage::

    uv run python experiments/e051-web-research-team/analysis/figure_data.py \
        --results experiments/e051-web-research-team/results --out figures/data

With ``--check`` the program writes nothing and compares its output, byte for
byte, with the files already in ``--out``.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

QWEN = "Qwen3.6-35B-A3B, reasoning off"
TERRA = "gpt-6.1-terra, reasoning on"


def fixed(value: float, decimals: int) -> str:
    """Format a number with a fixed number of decimals."""
    return f"{value:.{decimals}f}"


def interval(estimate: Mapping[str, Any], decimals: int) -> list[str]:
    """Return estimate, lower and upper end formatted for a figure row."""
    keys = ("estimate", "ci_low", "ci_high")
    values = [float(estimate[k]) for k in keys]
    return [fixed(v, decimals) for v in values]


def to_csv(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """Render rows as CSV with minimal quoting and Unix line ends."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


def decomposition(summary: Mapping[str, Any]) -> dict[str, str]:
    """Return the two data files of Figure 5.3."""
    main, terra = summary["main_collection"], summary["terra_collection"]
    accuracy = main["accuracy"]["all"]["team_minus_single_agent"]
    terra_accuracy = terra["accuracy"]["team_minus_single_agent"]
    returned = main["decisive_part"]["all"]["returned"]
    both = {
        name: main["decisive_part"][name]["accuracy_where_returned"]
        for name in main["decisive_part"]
    }
    differences = [
        [
            1,
            1,
            1,
            *interval(accuracy, 3),
            "accuracy: team without the observer minus single agent",
            QWEN,
            accuracy["questions"],
        ],
        [
            2,
            1,
            0,
            *interval(terra_accuracy, 3),
            "accuracy: team minus single agent",
            TERRA,
            terra_accuracy["questions"],
        ],
        [
            4,
            2,
            0,
            *interval(returned, 3),
            "share of runs with a decisive part returned: team minus single agent",
            QWEN,
            returned["questions"],
        ],
        [
            6,
            3,
            0,
            *interval(both["all"], 3),
            "accuracy where the part reaches both: team minus single agent",
            QWEN,
            both["all"]["questions"],
        ],
        [
            7,
            3,
            0,
            *interval(both["held_out"], 3),
            "the same on the held-out questions only",
            QWEN,
            both["held_out"]["questions"],
        ],
        [
            8,
            3,
            0,
            *interval(both["development"], 3),
            "the same on the development questions only",
            QWEN,
            both["development"]["questions"],
        ],
    ]
    tokens = [
        [1, *interval(main["token_ratio"]["all"], 3), QWEN],
        [2, *interval(terra["token_ratio"], 2), TERRA],
    ]
    return {
        "res-decomposition-differences.csv": to_csv(
            [
                "plot_row",
                "group",
                "highlighted",
                "estimate",
                "ci_low",
                "ci_high",
                "measure",
                "model",
                "questions",
            ],
            differences,
        ),
        "res-decomposition-tokens.csv": to_csv(
            ["plot_row", "token_ratio", "token_ratio_ci_low", "token_ratio_ci_high", "model"],
            tokens,
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Write or check the figure data files.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).

    Returns:
        0 on success, 1 when ``--check`` finds a difference.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    summary = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))
    files = decomposition(summary)
    status = 0
    for name, text in files.items():
        target = args.out / name
        if args.check:
            same = target.read_bytes() == text.encode("utf-8")
            print(f"{target}: {'identical' if same else 'DIFFERENT'}")
            status |= 0 if same else 1
        else:
            target.write_text(text, encoding="utf-8")
            print(f"wrote {target}")
    return status


if __name__ == "__main__":
    sys.exit(main())
