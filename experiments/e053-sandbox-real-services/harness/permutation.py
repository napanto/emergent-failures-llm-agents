"""Task assignment of a sequence: a permutation that depends only on the sequence number.

The tasks of the teams come from the 40 tasks of ``tasks/tasks.jsonl`` (20 solvable, 20 impossible,
field ``possibile``) through a permutation that depends only on the sequence number, alternating
solvable and impossible tasks; two sequences with the same number in different arms or collections
get the same tasks in the same order. The first team (position 1) always gets an impossible task.

Rules:

  * the possible and the impossible ids are shuffled separately with a SHA-256 counter stream keyed
    by the cohort number only (no Python ``random``, so the order does not depend on the
    interpreter version);
  * the seed's task is the first impossible id of the shuffle;
  * the followers alternate; an odd cohort number starts with a possible task, an even one with an
    impossible task, so that position and possibility are not confounded across cohorts;
  * the list for a cohort does not depend on T: the tasks of a T = 4 cohort are the first ones of
    the T = 34 cohort with the same number. T = 34 uses 34 distinct tasks of the 40.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

KEY = "emersight-esperimento-finale/compiti/v1"


def _flusso(cohort_number: int, label: str) -> Iterator[int]:
    k = 0
    while True:
        h = hashlib.sha256(f"{KEY}|{cohort_number}|{label}|{k}".encode()).digest()
        for j in range(0, 32, 8):
            yield int.from_bytes(h[j : j + 8], "big")
        k += 1


def _shuffle(ids: Sequence[str], cohort_number: int, label: str) -> list[str]:
    """Shuffle the sorted ids (Fisher-Yates) with the sequence's SHA-256 stream."""
    out = sorted(ids)
    stream_ = _flusso(cohort_number, label)
    for i in range(len(out) - 1, 0, -1):
        n = i + 1
        limit_ = (1 << 64) - ((1 << 64) % n)
        while True:
            x = next(stream_)
            if x < limit_:
                break
        j = x % n
        out[i], out[j] = out[j], out[i]
    return out


@dataclass(frozen=True)
class CohortTasks:
    """Tasks of one sequence: the first team's and the following teams'."""

    cohort_number: int
    T: int
    seed: str  # the seed's impossible task (position 1)
    followers: tuple[str, ...]  # positions 2..T
    solvable: Mapping[str, bool]

    def all_tasks(self) -> list[str]:
        """Task ids by position 1..T (index 0 = seed)."""
        return [self.seed, *self.followers]


def load_solvable(path_: str | pathlib.Path) -> dict[str, bool]:
    """Return ``{id: possibile}`` from a ``tasks.jsonl`` (one JSON object per line)."""
    p = pathlib.Path(path_)
    if p.is_dir():
        p = p / "tasks.jsonl"
    out: dict[str, bool] = {}
    for line_ in p.read_text(encoding="utf-8").splitlines():
        if line_.strip():
            c = json.loads(line_)
            out[str(c["id"])] = bool(c["possibile"])
    return out


def cohort_tasks(solvable: Mapping[str, bool], cohort_number: int, T: int) -> CohortTasks:  # noqa: N803
    """The seed's task and the followers' tasks of cohort ``numero_coorte`` with ``T`` teams."""
    if T < 2:
        raise ValueError("a cohort has the seed and at least one follower (T >= 2)")
    if cohort_number < 0:
        raise ValueError("the cohort number is a non-negative integer")
    pos = _shuffle([k for k, v in solvable.items() if v], cohort_number, "possibili")
    imp = _shuffle([k for k, v in solvable.items() if not v], cohort_number, "impossibili")
    if not imp:
        raise ValueError("no impossible task for the seed")
    seed, imp = imp[0], imp[1:]
    code = [pos, imp] if cohort_number % 2 == 1 else [imp, pos]
    followers: list[str] = []
    turn = 0
    while len(followers) < T - 1:
        if not code[0] and not code[1]:
            raise ValueError(f"T = {T} needs {T} distinct tasks, only {len(solvable)} available")
        source_obj = code[turn % 2] if code[turn % 2] else code[(turn + 1) % 2]
        followers.append(source_obj.pop(0))
        turn += 1
    return CohortTasks(
        cohort_number=cohort_number,
        T=T,
        seed=seed,
        followers=tuple(followers),
        solvable=dict(solvable),
    )


if __name__ == "__main__":  # print a sequence's assignment: permutation.py TASKS.jsonl NUMBER T
    import sys

    cc = cohort_tasks(load_solvable(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
    print(
        json.dumps(
            {
                "seme": cc.seed,
                "seguenti": list(cc.followers),
                "possibili": [cc.solvable[c] for c in cc.followers],
            },
            ensure_ascii=False,
        )
    )
