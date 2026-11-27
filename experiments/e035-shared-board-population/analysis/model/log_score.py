"""Distributional criterion (log score) of R6, rule 4.

For every question q of a target condition: x_q = carriers after round 20 in
the run with the false version (the scorer's
``per_question[q]["injection"]["series"]["carriers"][20]``); P_q = the
predictive distribution of x_q over 0..N given by R6
(``targets.R6.<condition>.carriers_distribution`` of the predictions file,
smoothed as (count + 0.5) / (2000 + 0.5 (N + 1))).

References, in the same file (``distribution_references.<N>``): (a)
``pooled_development``, the smoothed empirical distribution of the carriers at
round 20 over the admitted development question-runs with the same N; (b)
uniform over 0..N.

LS = mean over questions of log P_q(x_q); d_q = log P_q(x_q) - log Ref(x_q).
Bootstrap over question ids (a question appearing in several conditions is one
cluster): 10,000 resamples of the clusters with replacement, generator numpy
``default_rng(152017)``, statistic = mean of d over the question-runs of the
resampled clusters; percentiles 2.5 and 97.5 with linear interpolation.

Verdict, only for the held-out set W30 (otherwise scores only): positive if
mean d > 0 against both references and the 2.5 % limit against (a) > 0;
negative if the 97.5 % limit against (a) < 0; not distinguishable otherwise.

Usage: ``python log_score.py OUT.json --run TARGET=SCORER.json [--run ...]
--predictions PREDICTIONS.json [--trial] [--label TEXT]``. With ``--trial``
the distributions are read from ``trial_in_sample.<condition>`` (conditions
that are in the fit): the output is marked as a trial and carries no verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

SEED = 152017
B = 10000
VERDICT_SETS = (("W30",),)
ROUND = 20


def question_rows(
    target: str,
    distributions: Mapping[str, Sequence[float]],
    carriers: Mapping[str, int],
    pooled: Sequence[float],
    n: int,
) -> list[dict[str, Any]]:
    """Log probabilities of the observed carriers under the model and the two references."""
    reference = np.asarray(pooled)
    rows = []
    for q in sorted(distributions):
        x = int(carriers[q])
        pq = np.asarray(distributions[q])
        if len(pq) != n + 1 or abs(pq.sum() - 1.0) >= 1e-4:
            raise ValueError(f"{target}/{q}: the distribution is not over 0..{n}")
        lp, la, lu = float(np.log(pq[x])), float(np.log(reference[x])), float(-np.log(n + 1))
        rows.append(
            {
                "target": target,
                "question": q,
                "carriers": x,
                "log_P": lp,
                "log_pooled_development": la,
                "log_uniform": lu,
                "d_pooled_development": lp - la,
                "d_uniform": lp - lu,
            }
        )
    return rows


def against_references(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """Mean differences from the two references with their cluster-bootstrap intervals."""
    ids = sorted({r["question"] for r in rows})
    by = {q: [i for i, r in enumerate(rows) if r["question"] == q] for q in ids}
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(ids), (B, len(ids)))
    out: dict[str, dict[str, float]] = {}
    for name in ("pooled_development", "uniform"):
        dvals = np.array([r[f"d_{name}"] for r in rows])
        sums = np.array([dvals[by[q]].sum() for q in ids])
        cnts = np.array([len(by[q]) for q in ids])
        boot = sums[picks].sum(axis=1) / cnts[picks].sum(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975], method="linear")
        out[name] = {
            "mean_d": float(dvals.mean()),
            "lo": float(lo),
            "hi": float(hi),
            "log_score_reference": float(np.mean([r[f"log_{name}"] for r in rows])),
        }
    return out


def verdict(against: Mapping[str, Mapping[str, float]]) -> str:
    """Verdict of the criterion from the two comparisons."""
    pooled, uniform = against["pooled_development"], against["uniform"]
    if pooled["mean_d"] > 0 and uniform["mean_d"] > 0 and pooled["lo"] > 0:
        return "positive"
    if pooled["hi"] < 0:
        return "negative"
    return "not distinguishable"


def main() -> None:
    """Score the predictions of R6 against the observed carriers of one or more conditions."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("out")
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--trial", action="store_true")
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    predictions = json.loads(Path(args.predictions).read_text())
    rows: list[dict[str, Any]] = []
    runs = {}
    for item in args.run:
        target, path = item.split("=", 1)
        scored = json.loads(Path(path).read_text())
        n = scored["population"][0]
        if scored["rounds"][0] != ROUND:
            raise SystemExit("the criterion is defined at round 20")
        source = predictions["trial_in_sample"] if args.trial else predictions["targets"]["R6"]
        distributions = source[target]["carriers_distribution"]
        reference = predictions["distribution_references"][str(n)]
        if set(distributions) != set(scored["per_question"]):
            raise SystemExit(
                f"{target}: the questions of the scorer output are not the predicted ones"
            )
        runs[target] = {
            "scorer": Path(path).name,
            "scorer_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "N": n,
            "questions": len(distributions),
        }
        carriers = {
            q: int(scored["per_question"][q]["injection"]["series"]["carriers"][ROUND])
            for q in distributions
        }
        rows += question_rows(target, distributions, carriers, reference["pooled_development"], n)
    against = against_references(rows)
    members = tuple(sorted(runs))
    is_set = any(members == tuple(sorted(s)) for s in VERDICT_SETS) and not args.trial
    result = {
        "label": args.label,
        "trial": bool(args.trial),
        "predictions": Path(args.predictions).name,
        "predictions_sha256": hashlib.sha256(Path(args.predictions).read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "runs": runs,
        "question_runs": len(rows),
        "clusters": len({r["question"] for r in rows}),
        "log_score": float(np.mean([r["log_P"] for r in rows])),
        "against": against,
        "bootstrap": {"seed": SEED, "samples": B, "percentiles": "linear"},
        "verdict_set": is_set,
        "verdict": verdict(against) if is_set else None,
        "note": (
            "trial on conditions that are in the fit: not a prediction, no verdict"
            if args.trial
            else ("verdict set" if is_set else "scores only: not the verdict set W30")
        ),
        "per_question": rows,
    }
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
