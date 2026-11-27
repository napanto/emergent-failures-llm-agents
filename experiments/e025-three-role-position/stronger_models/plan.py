r"""Write the frozen plans of calls: the Flex-against-standard check and the four model cells.

The check sends 40 requests (20 blocks with the stored answer before the
dialogue and 20 others with it after) twice on each service tier to
gpt-6-luna and gpt-6.1-terra, to test whether the Flex tier and the standard
tier give interchangeable replies. Each cell sends the 194 requests once to
one model on the Flex tier. No network call is made. Usage::

    uv run python experiments/e025-three-role-position/stronger_models/plan.py \
        --requests REQUESTS.jsonl --out PLANS
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import canonical, digest, keep, load_requests

SELECTION_SEED = 20261107
ORDER_SEED = 20261108
CHECK_MODELS = ("gpt-6-luna", "gpt-6.1-terra")
CHECK_EFFORT = "medium"
TIERS = ("flex", "default")
REPLICATES = (1, 2)
PER_POSITION = 20
CELLS = (
    ("gpt-6-luna", "medium"),
    ("gpt-6.1-terra", "medium"),
    ("gpt-6.1-sol", "medium"),
    ("gpt-6-astra", "low"),
)
COMMON = {"max_output_tokens": 4096, "prompt_cache_mode": "explicit"}


def check_anchors(rows: list[dict[str, Any]]) -> list[str]:
    """Forty distinct blocks: twenty of a seeded shuffle before, the next twenty after."""
    blocks = sorted({row["block"] for row in rows})
    random.Random(SELECTION_SEED).shuffle(blocks)
    first, last = blocks[:PER_POSITION], blocks[PER_POSITION : 2 * PER_POSITION]
    return [block + "/control" for block in first] + [block + "/field_position" for block in last]


def check_plan(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Plan of the Flex-against-standard check."""
    calls = [
        {
            "call_id": f"{anchor}#{model}#{tier}#{replicate}",
            "anchor_id": anchor,
            "model": model,
            "reasoning_effort": CHECK_EFFORT,
            "service_tier": tier,
            "replicate": replicate,
        }
        for anchor in check_anchors(rows)
        for model in CHECK_MODELS
        for tier in TIERS
        for replicate in REPLICATES
    ]
    random.Random(ORDER_SEED).shuffle(calls)
    return {
        **COMMON,
        "name": "flex-check",
        "phase": "check",
        "selection_seed": SELECTION_SEED,
        "order_seed": ORDER_SEED,
        "calls": calls,
    }


def cell_name(model: str, effort: str) -> str:
    """Name of the cell of one model and effort on the Flex tier."""
    return f"{model}-{effort}-flex"


def cell_plan(rows: list[dict[str, Any]], model: str, effort: str) -> dict[str, Any]:
    """Plan of one cell: every request once, in the order of the request file."""
    calls = [
        {
            "call_id": row["id"],
            "anchor_id": row["id"],
            "model": model,
            "reasoning_effort": effort,
            "service_tier": "flex",
            "replicate": 1,
        }
        for row in rows
    ]
    return {**COMMON, "name": cell_name(model, effort), "phase": "stage1", "calls": calls}


def main() -> None:
    """Write the five plans once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = load_requests(args.requests)
    plans = [check_plan(rows), *(cell_plan(rows, model, effort) for model, effort in CELLS)]
    for plan in plans:
        text = json.dumps(plan, ensure_ascii=False, indent=0, sort_keys=True) + "\n"
        keep(args.out / (plan["name"] + ".json"), text)
        print(plan["name"], len(plan["calls"]), digest(canonical(plan)))


if __name__ == "__main__":
    main()
