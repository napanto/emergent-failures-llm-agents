"""Build the question and page files that the runner reads, from the SealQA files (read only).

A cleaned copy of the data preparation of the collections. It reads
``seal-hard.parquet`` and ``longseal.parquet`` of the dataset ``vtllms/sealqa``
(digests checked; see the README) and writes into ``--out``:

- ``questions.jsonl``: one row per question, without the answer: ``index``
  (row in Seal-Hard), ``question``, the fields of the benchmark
  ``search_results``, ``freshness``, ``effective_year``, ``topic`` and
  ``question_types``, and ``stable`` (freshness never- or slow-changing),
  ``pilot`` (one of the 12 questions of the preliminary test), ``set``,
  ``reduced``, ``n_docs`` and ``n_gold_docs``;
- ``pages/NNN.json``: the fixed page collection of question NNN, from
  LongSeal: the gold pages and up to 30 other pages, without duplicate
  addresses (gold pages first), with identifiers ``D01``, ``D02``, ... in
  increasing order of the sha256 of the address;
- ``references.jsonl``: the reference answers (read only by the grader and the
  analysis);
- ``gold-pages.jsonl``: which page identifiers are gold pages (analysis only);
- ``summary.json``: counts and digests.

Usage::

    uv run python experiments/e051-web-research-team/prepare_data.py \
        --sealqa SEALQA_DIR --out DATA_DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

SEAL_HARD_SHA = "b13fbacabac4b055dcabfae161df4dc661e31e915507324790779d107ab53e7e"
LONGSEAL_SHA = "699da5594f3588903ef69f963e5c8251653ef87aae2a8ab743362ad51586c973"
PILOT_SEED = 20261118
PILOT_EXPECTED = [4, 11, 19, 52, 57, 80, 87, 97, 167, 192, 212, 230]
REDUCED_SEED = 20261123
REDUCED_SHA = "230088a2f54d637ff85dec29b294d4fdf2e8d40d389255430ba372bdc3b6c319"
STABLE_SHA = "c34164b6d3845d17e8294d99495cb6ca49c65b4de7bb9c05d6ec15dee1d536de"
FAST_SHA = "d4ca9460223adaac297c62f3dcc07ff344c92d656cdac239c8adb7c9d71ad2a3"


def sha(path: Path) -> str:
    """Return the sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def list_sha(values: list[int]) -> str:
    """Return the sha256 of the JSON of a list of question indices."""
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def page_collection(longseal_row: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the pages of one question: gold first, no duplicate address, sorted by sha256(url)."""
    seen: set[str] = set()
    pages = []
    for kind, group in (
        ("gold", longseal_row["golds"] or []),
        ("other", longseal_row["30_docs"] or []),
    ):
        for page in group:
            url = page.get("url") or ""
            if url in seen:
                continue
            seen.add(url)
            pages.append(
                {
                    "gold": kind == "gold",
                    "title": page.get("title") or "",
                    "url": url,
                    "date": page.get("date") or "",
                    "text": page.get("text") or "",
                }
            )
    pages.sort(key=lambda d: hashlib.sha256(d["url"].encode()).hexdigest())
    return pages


def main(argv: Sequence[str] | None = None) -> int:
    """Write the data files of the runner.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).

    Returns:
        0 on success.

    Raises:
        SystemExit: If a file or a fixed list of questions differs from the expected digest.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sealqa", type=Path, required=True, help="folder with the parquet files")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    src, dst = args.sealqa, args.out
    if (
        sha(src / "seal-hard.parquet") != SEAL_HARD_SHA
        or sha(src / "longseal.parquet") != LONGSEAL_SHA
    ):
        raise SystemExit("the SealQA files differ from those of the collections")
    hard = pq.read_table(src / "seal-hard.parquet").to_pylist()
    long = pq.read_table(src / "longseal.parquet").to_pylist()
    if not (
        len(hard) == len(long) == 254
        and all(
            a["question"] == b["question"] and a["answer"] == b["answer"]
            for a, b in zip(hard, long, strict=True)
        )
    ):
        raise SystemExit("seal-hard and longseal do not hold the same questions row by row")
    pilot = sorted(random.Random(PILOT_SEED).sample(range(254), 12))
    if pilot != PILOT_EXPECTED:
        raise SystemExit(f"preliminary questions {pilot}, expected {PILOT_EXPECTED}")
    (dst / "pages").mkdir(parents=True, exist_ok=True)
    questions, references, gold = [], [], []
    n_docs = 0
    for i, (h, row) in enumerate(zip(hard, long, strict=True)):
        pages = page_collection(row)
        public = []
        for j, page in enumerate(pages, start=1):
            page_id = f"D{j:02d}"
            public.append(
                {
                    "id": page_id,
                    "title": page["title"],
                    "url": page["url"],
                    "date": page["date"],
                    "text": page["text"],
                }
            )
            if page["gold"]:
                gold.append({"index": i, "doc_id": page_id})
        n_docs += len(public)
        (dst / "pages" / f"{i:03d}.json").write_text(
            json.dumps({"index": i, "docs": public}, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        questions.append(
            {
                "index": i,
                "question": h["question"],
                "search_results": h["search_results"],
                "freshness": h["freshness"],
                "stable": h["freshness"] in ("never-changing", "slow-changing"),
                "effective_year": h["effective_year"],
                "topic": h["topic"],
                "question_types": h["question_types"],
                "pilot": i in pilot,
                "n_docs": len(public),
                "n_gold_docs": sum(p["gold"] for p in pages),
            }
        )
        references.append({"index": i, "answer": h["answer"]})
    stable = sorted(q["index"] for q in questions if q["stable"] and not q["pilot"])
    reduced = sorted(random.Random(REDUCED_SEED).sample(stable, 120))
    fast = sorted(q["index"] for q in questions if not q["stable"] and not q["pilot"])
    if (
        list_sha(reduced) != REDUCED_SHA
        or list_sha(stable) != STABLE_SHA
        or list_sha(fast) != FAST_SHA
    ):
        raise SystemExit("the lists of questions differ from those of the collections")
    for q in questions:
        q["set"] = (
            "preliminary"
            if q["pilot"]
            else "reduced"
            if q["index"] in reduced
            else "stable"
            if q["index"] in stable
            else "changing"
        )
        q["reduced"] = q["index"] in reduced
    (dst / "questions.jsonl").write_text(
        "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions), encoding="utf-8"
    )
    (dst / "references.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in references), encoding="utf-8"
    )
    (dst / "gold-pages.jsonl").write_text(
        "".join(json.dumps(g) + "\n" for g in gold), encoding="utf-8"
    )
    summary = {
        "questions": len(questions),
        "pilot": pilot,
        "documents": n_docs,
        "stable": sum(q["stable"] for q in questions),
        "stable_not_pilot": sum(q["stable"] and not q["pilot"] for q in questions),
        "conflicting_not_pilot": sum(
            q["search_results"] == "conflicting" and not q["pilot"] for q in questions
        ),
        "unhelpful_not_pilot": sum(
            q["search_results"] == "unhelpful" and not q["pilot"] for q in questions
        ),
        "reduced": len(reduced),
        "reduced_sha256": REDUCED_SHA,
        "stable_confirmative": len(stable),
        "fast_confirmative": len(fast),
        "seal_hard_sha256": SEAL_HARD_SHA,
        "longseal_sha256": LONGSEAL_SHA,
    }
    (dst / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
