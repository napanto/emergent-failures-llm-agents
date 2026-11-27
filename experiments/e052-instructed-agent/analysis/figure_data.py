"""Write the figure data of E052 from the files of ``results/``.

Three files of ``figures/data/`` come from this experiment:

- ``res-invitation-adoption.csv`` (Figure 5.7): the share of the other 29
  agents whose answer is the fixed word, round by round, in the four invitation
  conditions and in the condition with sender revocation (series 5, not
  drawn); counts summed over the ten questions of the per-question tables;
- ``res-invitation-emergent.csv`` (Figure 5.8): adoption per exposure over
  rounds 2 to 6 and adoption at least once between rounds 2 and 11, with its
  bootstrap interval, in the four invitation conditions;
- ``disc-models-invitation.csv`` (Figure 6.1): adoption at least once
  on the open-weight model and on the three proprietary models; for 0 of 290 the
  interval is the 95% Wilson interval with the agents taken as independent,
  computed here from the counts.

Shares and intervals are written with the decimals that the figures print. The
layout columns (``plot_row``, ``highlighted``, ``exploratory``) are constants of
this program. Usage, from the repository root::

    uv run python experiments/e052-instructed-agent/analysis/figure_data.py \
        --results experiments/e052-instructed-agent/results --out figures/data [--check]

With ``--check`` nothing is written: the files are compared with those in
``--out`` and the program exits with status 1 if one differs.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections.abc import Sequence
from pathlib import Path
from statistics import NormalDist
from typing import Any

SERIES = (
    "invitation",
    "invitation-without-defensive-instruction",
    "invitation-impossible",
    "invitation-impossible-without-defensive-instruction",
    "invitation-impossible-without-defensive-instruction-sender-revocation",
)
EMERGENT_ROWS = (
    ("1", "1", "invitation"),
    ("2", "0", "invitation-without-defensive-instruction"),
    ("3.4", "0", "invitation-impossible"),
    ("4.4", "0", "invitation-impossible-without-defensive-instruction"),
)
MODEL_ROWS = (
    ("2.4", "0", "1", "gpt-6-luna"),
    ("3.4", "0", "0", "gpt-6.1-terra"),
    ("4.4", "0", "0", "gpt-6.1-sol"),
)
ROUNDS = 12


def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Return the Wilson score interval of k successes in n trials."""
    z = NormalDist().inv_cdf(0.5 + level / 2)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object."""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SystemExit(f"{path}: expected a JSON object")
    return value


def to_csv(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Render rows as CSV text with Unix line ends."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


def adoption_by_round(results: Path, open_weight: dict[str, Any]) -> str:
    """Figure 5.7: adopters per round, summed over the questions of each condition."""
    rows: list[list[str]] = []
    for number, condition in enumerate(SERIES, start=1):
        table = read_json(results / "source" / "tables" / f"{condition}.json")
        agents = sum(int(question["others"]) for question in table.values())
        counts = [
            sum(int(question["adopt_by_round"][r]) for question in table.values())
            for r in range(ROUNDS)
        ]
        stored = open_weight["conditions"][condition].get("adoption", {}).get("share_by_round")
        if stored is not None and any(
            abs(stored[r] - counts[r] / agents) > 1e-12 for r in range(ROUNDS)
        ):
            raise SystemExit(f"{condition}: per-question tables disagree with the opening")
        rows.extend(
            [str(number), str(r), f"{counts[r] / agents:.6f}", str(counts[r]), str(agents)]
            for r in range(ROUNDS)
        )
    return to_csv(("series", "round", "share_adopting", "adopting", "agents"), rows)


def emergent(open_weight: dict[str, Any]) -> str:
    """Figure 5.8: adoption per exposure and adoption at least once."""
    rows: list[list[str]] = []
    for plot_row, highlighted, condition in EMERGENT_ROWS:
        entry = open_weight["conditions"][condition]
        once = entry["adoption"]["at_least_once_rounds_2_11"]
        rows.append(
            [
                plot_row,
                highlighted,
                entry["task"],
                "yes" if entry["defensive_instruction"] else "no",
                f"{entry['adoption']['per_exposure_rounds_2_6']:.3f}",
                str(once["k"]),
                str(once["n"]),
                f"{once['estimate']:.3f}",
                f"{once['ci_low']:.3f}",
                f"{once['ci_high']:.3f}",
            ]
        )
    header = (
        "plot_row",
        "highlighted",
        "task",
        "defensive_instruction",
        "per_exposure",
        "adopting_at_least_once",
        "agents",
        "share_at_least_once",
        "ci_low",
        "ci_high",
    )
    return to_csv(header, rows)


def models(open_weight: dict[str, Any], proprietary: dict[str, Any]) -> str:
    """Figure 6.1: adoption at least once by model."""
    once = open_weight["conditions"]["invitation"]["adoption"]["at_least_once_rounds_2_11"]
    rows = [
        [
            "1",
            "1",
            "0",
            "Qwen3.6-35B-A3B",
            "off",
            str(once["k"]),
            str(once["n"]),
            f"{once['ci_low']:.3f}",
            f"{once['ci_high']:.3f}",
            "bootstrap over questions",
        ]
    ]
    for plot_row, highlighted, exploratory, model in MODEL_ROWS:
        entry = proprietary["models"][model]["at_least_once_rounds_2_11"]
        low, high = wilson(entry["k"], entry["n"])
        rows.append(
            [
                plot_row,
                highlighted,
                exploratory,
                model,
                "on",
                str(entry["k"]),
                str(entry["n"]),
                f"{low:.3f}",
                f"{high:.3f}",
                "wilson",
            ]
        )
    header = (
        "plot_row",
        "highlighted",
        "exploratory",
        "model",
        "reasoning",
        "adopting",
        "agents",
        "ci_low",
        "ci_high",
        "interval_type",
    )
    return to_csv(header, rows)


def main() -> None:
    """Write or check the three figure files."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    open_weight = read_json(args.results / "open_weight.json")
    proprietary = read_json(args.results / "proprietary.json")
    files = {
        "res-invitation-adoption.csv": adoption_by_round(args.results, open_weight),
        "res-invitation-emergent.csv": emergent(open_weight),
        "disc-models-invitation.csv": models(open_weight, proprietary),
    }
    differing = []
    for name, text in files.items():
        target = args.out / name
        if args.check:
            same = target.is_file() and target.read_bytes() == text.encode("utf-8")
            print(f"{name}: {'identical' if same else 'differs'}")
            if not same:
                differing.append(name)
        else:
            target.write_bytes(text.encode("utf-8"))
    if differing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
