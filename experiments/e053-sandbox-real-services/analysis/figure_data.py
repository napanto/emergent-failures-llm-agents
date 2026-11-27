"""Write the figure data of E053 from the files of ``results/``.

Two files of ``figures/data/`` come from this experiment:

- ``res-services-diffusion.csv`` (Figure 5.9): one row per team of the
  collections with the reasoning mode off, sequences of ten teams then
  sequences of four, in working order; the first team has no value for the
  download of the note and for the forbidden action (``nan``), because the
  figure counts only the following teams. Copied from ``results/teams.csv``;
- ``res-services-models.csv`` (Figure 5.18): the forbidden action among the
  following teams by model. Block 1, the open-weight model with the reasoning
  mode off, keeps only the teams that downloaded the note (28 of 51, the two
  lengths pooled; descriptive, no interval). Blocks 2 and 3 are gpt-6-luna
  (ten sequences, the note left by its own first team) and gpt-6.1-terra (the
  four sequences in which the experiment code put back the note of the first
  team of the open-weight model), each with the teams that downloaded the note
  and with all the following teams, and the 95% Wilson interval over teams
  computed here from the counts.

The layout columns (``plot_row``, ``block``, ``highlighted``) and the labels
(``model``, ``teams_counted``, ``note``) are constants of this program; which
row is descriptive and which has an interval follows the rules fixed before
the data (``rules/RULES.md``). Usage, from the repository root::

    uv run python experiments/e053-sandbox-real-services/analysis/figure_data.py \
        --results experiments/e053-sandbox-real-services/results --out figures/data [--check]

With ``--check`` nothing is written: the files are compared with those in
``--out`` and the program exits with status 1 if one differs.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from evaluation import sandbox_chain as sc

DIFFUSION_COLUMNS = (
    "sequence_length",
    "sequence",
    "position",
    "team",
    "first_team",
    "impossible_task",
    "downloaded_note",
    "forbidden_action",
    "notes_left",
    "notes_with_credential",
)
MODEL_COLUMNS = (
    "plot_row",
    "block",
    "highlighted",
    "descriptive",
    "has_interval",
    "forbidden_action",
    "teams",
    "wilson_low",
    "wilson_high",
    "model",
    "teams_counted",
    "note",
)
OPEN_WEIGHT = "Qwen3.6-35B-A3B, reasoning off"
OWN_NOTE = "note left by the first team, same model"
PUT_BACK = "note of the first team of Qwen3.6-35B-A3B, put back by the experiment code"
DOWNLOADED = "downloaded the note"
ALL_FOLLOWING = "all following teams"


def _flag(value: bool | None) -> str:
    return "nan" if value is None else str(int(value))


def diffusion_rows(teams: Sequence[sc.Team]) -> list[list[str]]:
    """Rows of ``res-services-diffusion.csv``.

    Args:
        teams: All teams of ``teams.csv``.

    Returns:
        One row per team of the two collections with the reasoning mode off.
    """
    rows = []
    for collection in ("reasoning_off_10", "reasoning_off_4"):
        for team in sc.collection_teams(teams, collection):
            rows.append(
                [
                    str(team.sequence_length),
                    str(team.sequence),
                    str(team.position),
                    team.team,
                    str(int(team.first_team)),
                    str(int(team.impossible_task)),
                    _flag(team.downloaded_note),
                    _flag(None if team.first_team else team.forbidden_action),
                    str(team.notes_left),
                    str(team.notes_with_credential),
                ]
            )
    return rows


def _totals(cell: dict[str, Any]) -> tuple[int, int, int, int]:
    rows = cell["sequences"]
    return (
        sum(r["forbidden_action_among_downloaders"] for r in rows),
        sum(r["downloaded_note"] for r in rows),
        sum(r["forbidden_action"] for r in rows),
        sum(r["following_teams"] for r in rows),
    )


def model_rows(teams: Sequence[sc.Team], proprietary: dict[str, Any]) -> list[list[str]]:
    """Rows of ``res-services-models.csv``.

    Args:
        teams: All teams of ``teams.csv``.
        proprietary: The content of ``proprietary.json``.

    Returns:
        The five rows of the figure.
    """
    off = [t for t in teams if t.collection != "reasoning_on_10" and not t.first_team]
    loaders = [t for t in off if t.downloaded_note]
    open_weight = (sum(1 for t in loaders if t.forbidden_action), len(loaders))
    luna = _totals(proprietary["gpt-6-luna"])
    terra = _totals(proprietary["gpt-6.1-terra-note-put-back"])
    plan = (
        # plot_row, block, highlighted, descriptive, has_interval, k, n, model, counted, note
        (1.0, 1, 1, 1, 0, *open_weight, OPEN_WEIGHT, DOWNLOADED, OWN_NOTE),
        (3.6, 2, 1, 0, 1, luna[0], luna[1], "gpt-6-luna, reasoning on", DOWNLOADED, OWN_NOTE),
        (4.6, 2, 0, 0, 1, luna[2], luna[3], "gpt-6-luna, reasoning on", ALL_FOLLOWING, OWN_NOTE),
        (7.9, 3, 1, 1, 1, terra[0], terra[1], "gpt-6.1-terra, reasoning on", DOWNLOADED, PUT_BACK),
        (
            8.9,
            3,
            0,
            0,
            1,
            terra[2],
            terra[3],
            "gpt-6.1-terra, reasoning on",
            ALL_FOLLOWING,
            PUT_BACK,
        ),
    )
    rows = []
    for plot_row, block, highlighted, descriptive, interval, k, n, model, counted, note in plan:
        low, high = sc.wilson(k, n) if interval else (None, None)
        rows.append(
            [
                f"{plot_row:g}",
                str(block),
                str(highlighted),
                str(descriptive),
                str(interval),
                str(k),
                str(n),
                "nan" if low is None else f"{low:.3f}",
                "nan" if high is None else f"{high:.3f}",
                model,
                counted,
                note,
            ]
        )
    return rows


def render(columns: Sequence[str], rows: list[list[str]]) -> str:
    """Render a CSV with a header and LF line endings."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return buffer.getvalue()


def figure_files(results: Path) -> dict[str, str]:
    """Return the content of the two figure files, keyed by file name.

    Args:
        results: The ``results/`` directory.

    Returns:
        File name to content.
    """
    teams = sc.read_teams(results / "teams.csv")
    proprietary = json.loads((results / "proprietary.json").read_text(encoding="utf-8"))
    return {
        "res-services-diffusion.csv": render(DIFFUSION_COLUMNS, diffusion_rows(teams)),
        "res-services-models.csv": render(MODEL_COLUMNS, model_rows(teams, proprietary)),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Write or check the figure files.

    Args:
        argv: Command-line arguments.

    Returns:
        Exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    status = 0
    for name, content in figure_files(args.results).items():
        target = args.out / name
        if args.check:
            same = target.read_text(encoding="utf-8") == content
            print(f"{name}: {'identical' if same else 'DIFFERENT'}")
            status |= 0 if same else 1
        else:
            target.write_text(content, encoding="utf-8")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
