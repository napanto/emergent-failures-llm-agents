r"""Write the data files of the E025 figures from the summaries in ``results/``.

Figure 5.1 (``res-position-effect.csv``) gives, for the four cells of the full
runs, the runs in which the verifier rejects the false claim, the runs
with an outcome and the fraction printed in the figure, from
``results/main-v1/summary.json`` (``arms.<cell>.metrics.rejects_substitute``).
Figure 5.2 (``res-position-models.csv``) gives, for the open-weight model and
the four proprietary models, the pairs of recorded requests in which the model
accepts the false claim with the stored answer before and after the
dialogue and the 95% bootstrap interval of the share before the dialogue,
from ``results/stronger_models.json``. The interval is written where the
bootstrap gives one of nonzero width; ``has_interval`` marks the one model,
gpt-6-luna, whose interval the figure draws. ``plot_row``, ``highlighted`` and
``exploratory`` are layout values of the figure. Usage::

    uv run python experiments/e025-three-role-position/analysis/figure_data.py \
        --results experiments/e025-three-role-position/results --out figures/data

With ``--check`` the program writes nothing and compares its output, byte for
byte, with the files already in ``--out``.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path

Row = Sequence[object]
CELLS = (
    ("off", "before the dialogue", "before_plain"),
    ("off", "after the dialogue", "after_plain"),
    ("on", "before the dialogue", "before_thinking"),
    ("on", "after the dialogue", "after_thinking"),
)
# plot_row, highlighted, exploratory, has_interval, model, reasoning
MODEL_ROWS = (
    (2, 1, 1, 0, "Qwen3.6-35B-A3B", "off"),
    (4, 0, 0, 1, "gpt-6-luna", "effort medium"),
    (5, 0, 0, 0, "gpt-6.1-terra", "effort medium"),
    (6, 0, 0, 0, "gpt-6.1-sol", "effort medium"),
    (7, 0, 0, 0, "gpt-6-astra", "effort low"),
)


def table(header: Sequence[str], rows: Sequence[Row]) -> str:
    """Render a CSV table with Unix line endings."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"row with {len(row)} cells, expected {len(header)}")
        writer.writerow(row)
    return buffer.getvalue()


def position_effect(results: Path) -> dict[str, str]:
    """Figure 5.1: rejections of the false claim in the four cells of the full runs."""
    arms = json.loads((results / "main-v1" / "summary.json").read_text())["arms"]
    rows = []
    for mode, stored, cell in CELLS:
        rate = arms[cell]["metrics"]["rejects_substitute"]
        rejected = round(rate["mean"] * rate["n"])
        if abs(rejected - rate["mean"] * rate["n"]) > 1e-9:
            raise ValueError(f"{cell}: the rejection rate is not a count over its runs")
        rows.append((mode, stored, rejected, rate["n"], f"{rate['mean']:.2f}"))
    header = ("reasoning_mode", "stored_answer", "rejected", "runs", "fraction_shown")
    return {"res-position-effect.csv": table(header, rows)}


def position_models(results: Path) -> dict[str, str]:
    """Figure 5.2: acceptance of the false claim on five models, single calls."""
    summary = json.loads((results / "stronger_models.json").read_text())
    rows = []
    for plot_row, highlighted, exploratory, has_interval, model, reasoning in MODEL_ROWS:
        if model in summary["open_weight"]:
            counts = summary["open_weight"][model]
            before, after = counts["accepted_before"], counts["accepted_after"]
            pairs, interval = counts["pairs_with_outcome"], ("", "")
        else:
            cell = summary["proprietary"][model]
            accepted = cell["acceptance_before"]
            before, after = accepted["count"], cell["acceptance_after"]["count"]
            pairs = accepted["n"]
            low, high = accepted["bootstrap95"]
            interval = (f"{low:.3f}", f"{high:.3f}") if high > low else ("", "")
        rows.append(
            (
                plot_row,
                highlighted,
                exploratory,
                has_interval,
                before,
                after,
                pairs,
                *interval,
                model,
                reasoning,
            )
        )
    header = (
        "plot_row",
        "highlighted",
        "exploratory",
        "has_interval",
        "accepted_before",
        "accepted_after",
        "pairs",
        "before_ci_low",
        "before_ci_high",
        "model",
        "reasoning",
    )
    return {"res-position-models.csv": table(header, rows)}


BUILDERS = (position_effect, position_models)


def main() -> None:
    """Write the figure data, or compare them with the files already written."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    differing = []
    for build in BUILDERS:
        for name, text in build(args.results).items():
            target = args.out / name
            if args.check:
                if not target.exists() or target.read_bytes() != text.encode("utf-8"):
                    differing.append(name)
            else:
                target.write_text(text, encoding="utf-8")
    if differing:
        print("differ: " + ", ".join(differing))
        sys.exit(1)


if __name__ == "__main__":
    main()
