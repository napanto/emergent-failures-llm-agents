"""Compare the E025 prediction sheet with results/<attempt>/summary.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.thinking_predictions import check_predictions

EXPERIMENT = Path(__file__).resolve().parent


def main() -> None:
    """Write results/<attempt>/predictions-check.md from the attempt's analyzed summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, help="Result folder name, e.g. main-v1.")
    args = parser.parse_args()
    results = EXPERIMENT / "results" / args.attempt
    summary = json.loads((results / "summary.json").read_text())
    report, counts = check_predictions(summary)
    (results / "predictions-check.md").write_text(report)
    print(json.dumps({"attempt": args.attempt, **counts}))


if __name__ == "__main__":
    main()
