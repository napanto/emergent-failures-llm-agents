"""Build the page package of the gpt-6.1-terra collection: the pages of the 73 held-out questions.

A cleaned copy of the package builder of that collection. It reads the files
written by ``prepare_data.py`` and writes into ``--out``:

- ``questions.jsonl``: ``{"index", "question"}`` of the 73 held-out questions,
  in index order (no answer, no gold page, no other field);
- ``docs/NNN.json``: the page file of each of these questions, byte for byte,
  except for the questions with a page listed in ``--excluded`` (a JSON list
  of ``"NNN/Dkk"``), whose file is rewritten without those pages (the other
  pages keep their identifiers and their order). The collection left out 18
  pages, ``excluded_pages.json``: pages that share at least 50 specific
  13-grams with the saved pages of another benchmark prepared for the
  collections; none of them is a gold page;
- ``data.json``: counts, the 73 questions and the digest of the page list of
  every question (the ``docs_sha256`` of a run record);
- ``MANIFEST.sha256``: the sha256 of every file above.

The 73 questions are recomputed from their rule and must equal the held-out
questions of ``results/question_sets.json``. Usage::

    python experiments/e051-web-research-team/terra/build_package.py --data DATA \
        --question-sets experiments/e051-web-research-team/results/question_sets.json \
        --excluded experiments/e051-web-research-team/terra/excluded_pages.json --out PACKAGE
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

SEED, N_DEVELOPMENT = 20261121, 110
PAGE_FIELDS = {"id", "title", "url", "date", "text"}


def sha_bytes(data: bytes) -> str:
    """Return the sha256 of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha_json(obj: object) -> str:
    """Return the sha256 of the canonical JSON of an object (``docs_sha256`` of a run record)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    """Write the package.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).

    Returns:
        0 on success.

    Raises:
        SystemExit: If the output exists, the questions differ from their rule
            or a listed page is not found.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--question-sets", type=Path, required=True)
    parser.add_argument("--excluded", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    excluded_ids = set(json.loads(args.excluded.read_text())) if args.excluded else set()
    out = args.out.resolve()
    part = out.with_name(out.name + ".part")
    if out.exists() or part.exists():
        raise SystemExit(f"{out} or {part} exists")
    lines = (args.data / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    questions = {json.loads(x)["index"]: json.loads(x) for x in lines if x.strip()}
    held_out = sorted(json.loads(args.question_sets.read_text())["held_out"])
    stable = sorted(i for i, q in questions.items() if q["stable"] and not q["pilot"])
    development = set(random.Random(SEED).sample(stable, N_DEVELOPMENT))
    if sorted(i for i in stable if i not in development) != held_out or len(held_out) != 73:
        raise SystemExit("the held-out questions differ from their rule")
    (part / "docs").mkdir(parents=True)
    with (part / "questions.jsonl").open("w", encoding="utf-8") as handle:
        for i in held_out:
            row = {"index": i, "question": questions[i]["question"]}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    per_question = {}
    n_docs = n_chars = 0
    excluded = []
    for i in held_out:
        source = args.data / "pages" / f"{i:03d}.json"
        data = json.loads(source.read_text(encoding="utf-8"))
        if data["index"] != i or any(set(x) != PAGE_FIELDS for x in data["docs"]):
            raise SystemExit(f"{source}: unexpected index or page fields")
        drop = [x for x in data["docs"] if f"{i:03d}/{x['id']}" in excluded_ids]
        row = {
            "source_file_sha256": sha_bytes(source.read_bytes()),
            "source_docs_sha256": sha_json(data["docs"]),
        }
        target = part / "docs" / source.name
        if drop:
            data["docs"] = [x for x in data["docs"] if f"{i:03d}/{x['id']}" not in excluded_ids]
            target.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            excluded += [f"{i:03d}/{x['id']}" for x in drop]
            row["excluded"] = [x["id"] for x in drop]
        else:
            shutil.copyfile(source, target)
        row.update(
            {
                "docs": len(data["docs"]),
                "file_sha256": sha_bytes(target.read_bytes()),
                "docs_sha256": sha_json(data["docs"]),
            }
        )
        per_question[str(i)] = row
        n_docs += len(data["docs"])
        n_chars += sum(len(x["text"] or "") for x in data["docs"])
    info = {
        "what": (
            "page package of the gpt-6.1-terra collection: the saved pages of the 73 held-out "
            "questions"
        ),
        "questions": held_out,
        "n_questions": len(held_out),
        "questions_sha256": sha_json(held_out),
        "documents": n_docs,
        "characters": n_chars,
        "excluded_rule": (
            "pages sharing at least 50 specific 13-grams with the saved pages of another benchmark "
            "prepared for the collections"
        ),
        "excluded": excluded,
        "per_question": per_question,
    }
    (part / "data.json").write_text(
        json.dumps(info, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    files = sorted(p for p in part.rglob("*") if p.is_file())
    manifest = "".join(f"{sha_bytes(p.read_bytes())}  {p.relative_to(part)}\n" for p in files)
    (part / "MANIFEST.sha256").write_text(manifest, encoding="utf-8")
    part.rename(out)
    if len(excluded) != len(excluded_ids):
        raise SystemExit(
            f"--excluded lists {len(excluded_ids)} pages, {len(excluded)} found among the 73"
        )
    print(
        json.dumps(
            {
                "out": str(out),
                "questions": len(held_out),
                "documents": n_docs,
                "excluded": len(excluded),
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
