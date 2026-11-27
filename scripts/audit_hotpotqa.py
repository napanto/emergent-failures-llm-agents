"""Generate a structural corpus audit before selecting experimental tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from workloads.corpus import load_hotpotqa


def main() -> None:
    """Read a pinned Parquet source and write its complete eligibility audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    corpus = load_hotpotqa(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(corpus.audit(), indent=2) + "\n", encoding="utf-8")
    print(
        f"{len(corpus.cases)} eligible / {corpus.source_rows} source rows; "
        f"{len(corpus.issues)} exclusions written to {args.output}"
    )


if __name__ == "__main__":
    main()
