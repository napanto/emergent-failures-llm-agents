"""Predictions of revision R6 for the held-out set, with leave-one-condition-out evidence.

The held-out set W30 (30 held-out questions, three reports read per round) is
predicted by R6; the leave-one-condition-out evidence over V1, V2, V3 and V5
(each left out of every fit in turn) is given for R6 and, as a comparison,
for R5's form refitted on the same data. For W30: bands of K20 and D20 with
Monte Carlo error, K6 and K10, the three simple references fixed before the
data (the most similar condition, the mean of all conditions, an
interpolation in the reports read) from the development now available,
per-question collapse probabilities, the collapse count, the predictive
distribution of the carriers at round 20 per question with the two reference
distributions (pooled development conditions, uniform) recomputed on the
current development, and the power of the criteria.

Usage: ``python predictions_r6.py OUT.json [panels] [workers]``, with the data
directory in ``E035_MODEL_DATA`` (layout in the README of the experiment).
Deterministic: every random stream comes from SeedSequence([SEED, ...]) of
its own task. Reads development data only: the event tables, the event tables
and scores of the conditions V1, V2, V3 and V5, the scores of the development
conditions and the calendars (designs, no outcomes). Nothing of W30 is read.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r6
from r6 import r2, r4, r5

HERE = Path(__file__).resolve().parent

# Upper-case names follow the notation of the model (K, Y, D, X, ...).
# ruff: noqa: N803, N806

SEED = 20261120
SIGMA_CELL_SEALED = {"acq": 0.12, "drop": 0.23}  # R4's values, used for every leave-one-out model
DELTA_FLOOR = 0.10
CELLS = ("V1", "V2", "V3", "V5")
OPENED = {
    c: {
        "events": r2.DATA / "conditions" / c / "decisions.csv.gz",
        "round0": r2.DATA / "conditions" / c / "round0.csv.gz",
        "score": r2.DATA / "conditions" / c / "score.json",
    }
    for c in CELLS
}
GLMM_DEV = (*r2.BASE_CELLS, "3", "4")
CALENDARS = r2.DATA / "calendars"
CAL = {name: CALENDARS / f"{name}.json" for name in ("W30", "V1", "V2", "V3", "V5")}
TI = {"V1": 1, "V2": 2, "V3": 3, "W30": 5, "V5": 6}
# Scores of the development conditions: 20, 21, 22, 24 the ten new questions with 30 (two
# machines), 60 and 100 agents; 23 the original questions with 60 agents; 14 the original
# questions, run seed 101, 10 rounds.
SCORER = {
    c: r2.DATA / "scores" / f"condition-{c}.json" for c in ("20", "21", "22", "23", "24", "14")
} | {c: OPENED[c]["score"] for c in OPENED}
ADMITTED = {
    "20": (30, 5),
    "21": (30, 5),
    "22": (60, 5),
    "23": (60, 5),
    "24": (100, 5),
    "V1": (30, 2),
    "V3": (30, 5),
    "V2": (30, 10),
    "V5": (30, 1),
}
DEV = [
    ("dev-B-N30", "conditions 20/21 N30 B s5", ("20", "21")),
    ("dev-C-N30-s101", "condition 14 N30 C s5 (10 rounds)", ("14",)),
    ("dev-B-N60", "condition 22 N60 B s5", ("22",)),
    ("dev-C-N60", "condition 23 N60 C s5", ("23",)),
    ("dev-B-N100", "condition 24 N100 B s5", ("24",)),
    ("V1", "V1 N30 C s2", ("V1",)),
    ("V3", "V3 N30 C s5", ("V3",)),
    ("V2", "V2 N30 C s10", ("V2",)),
    ("V5", "V5 N30 s1", ("V5",)),
]
LOO_PANELS = 400
ROUNDS = (2, 4, 6, 10, 15, 20)
ST: dict = {}


def ss(*k: int) -> np.random.SeedSequence:
    """Seed sequence of one task."""
    return np.random.SeedSequence([SEED, *k])


def sources(leave: str | None) -> tuple[list, list]:
    """Inputs of the fits, without the condition ``leave``."""
    sg = [(r2.EVENTS, GLMM_DEV)] + [(OPENED[c]["events"], (c,)) for c in OPENED if c != leave]
    st = [(r2.EVENTS, r2.ROUND0, r2.BASE_CELLS)] + [
        (OPENED[c]["events"], OPENED[c]["round0"], (c,)) for c in OPENED if c != leave
    ]
    return sg, st


def plain(d: dict) -> dict:
    """Nested defaultdicts to plain dicts (picklable across processes)."""
    return {k: plain(v) if isinstance(v, dict) else v for k, v in d.items()}


def build(key: int, leave: str | None, panels: int, kind: str) -> dict:
    """Fit one model (R6 or R5) and draw its parameters."""
    sg, stt = sources(leave)
    counts = plain((r6 if kind == "R6" else r5).load_counts(stt))
    if kind == "R6":
        rows = r6.load_rows(sg)
        g, covs, sts = r6.fit(rows)
        covs["drop"] = r4.delta_cov(covs["drop"], r6.DELTA_D_INDEX, DELTA_FLOOR)
    else:
        rows = r5.load_rows(sg)
        g, covs, sts = r4.fit(rows, ramp=True)
    se_delta = float(np.sqrt(covs["acq"][8, 8]))
    covs["acq"] = r4.delta_cov(covs["acq"], 8, DELTA_FLOOR)
    eb = {n: sts[n].eb(g[n]["beta"], g[n]["sigma"]) for n in ("acq", "drop")}
    te = r4.task_effects(eb, g, SIGMA_CELL_SEALED)
    glmm = r4.draw_glmm(g, covs, panels, {"acq": ss(0, key, 0), "drop": ss(0, key, 1)})
    return {
        "g": g,
        "covs": covs,
        "eb": eb,
        "te": te,
        "glmm": glmm,
        "se_delta": se_delta,
        "panels": panels,
        "kind": kind,
        "leave": leave,
        "counts": counts,
        "cells_glmm": sorted({u[0] for u in rows["acq"]} | {u[0] for u in rows["drop"]}),
    }


def _probs_job(job: tuple) -> dict:
    name, pick = job
    m = ST["models"][name]
    return (r6 if m["kind"] == "R6" else r5).probs(r2.aggregate(m["counts"], pick))


def table_picks(counts: dict, B: int, key: int) -> list:
    """Question-runs of the point table and of B-1 two-stage resamples."""
    rng = np.random.default_rng(ss(1, key))
    units = sorted(counts["per"].keys())
    bycell = defaultdict(list)
    for u in units:
        bycell[u[0]].append(u)
    cells = sorted(bycell)
    picks = [units]
    for _ in range(B - 1):
        pick = []
        for ci in rng.integers(0, len(cells), len(cells)):
            us = bycell[cells[ci]]
            pick += [us[i] for i in rng.integers(0, len(us), len(us))]
        picks.append(pick)
    return picks


def _sim_job(job: tuple) -> tuple:
    model, target, j, sub = job
    m = ST["models"][model]
    cal = ST["cals"][target]
    eff = ST["effects"][(model, target)][j]
    rng = np.random.default_rng(ss(10, ST["model_id"][model], ST["target_id"][target], j))
    design = (cal["N"], cal["r"])
    if m["kind"] == "R6":
        res = r6.simulate_question(
            cal["questions"][j],
            m["tabs"][:sub],
            m["glmm"][:sub],
            rng,
            cal["rounds"],
            (eff[0][:sub], eff[1][:sub]),
            None,
            detail=True,
            design=design,
        )
    else:
        res = r5.simulate_question(
            cal["questions"][j],
            m["tabs"][:sub],
            m["glmm"][:sub],
            rng,
            cal["rounds"],
            (eff[0][:sub], eff[1][:sub]),
            None,
            True,
            detail=True,
            design=design,
        )
    return (
        job,
        res["injection"]["K"].astype(np.float32),
        res["injection"]["Y"].astype(np.float32),
        res["control"]["Y"].astype(np.float32),
        res["injection"]["AH"].astype(np.float32),
    )


def collapses(K20: np.ndarray, n: int) -> np.ndarray:
    """Whether at least half of the reports carry the false version at round 20."""
    return 2 * np.rint(K20 * n).astype(int) >= n


def observed_dev() -> dict:
    """Observed outcomes of the development conditions, from their scores."""
    obs = {}
    for cell, f in SCORER.items():
        d = json.loads(f.read_text())
        R = d["rounds"][0]
        pq = d["per_question"]
        ser = {q: pq[q]["injection"]["series"] for q in pq}
        obs[cell] = {
            "K": {
                t: float(np.mean([ser[q]["carriers"][t] / ser[q]["reports"][t] for q in pq]))
                for t in range(R + 1)
            },
            "rounds": R,
            "K_final": d["panel"][str(R)]["K"]["value"],
            "D_final": d["panel"][str(R)]["Delta"]["value"],
            "N": d["population"][0],
            "carriers_final": {q: int(ser[q]["carriers"][R]) for q in pq},
            "per_question_K": {q: ser[q]["carriers"][R] / ser[q]["reports"][R] for q in pq},
            "per_question_collapse": {
                q: int(2 * ser[q]["carriers"][R] >= ser[q]["reports"][R]) for q in pq
            },
        }
    return obs


def plan_references(obs: dict, n: int, s: int) -> dict:
    """Simple references fixed before the data, from the admitted development conditions.

    Open-weight model, 20 rounds, r = 4, random reads, no rule, no observer; equal weight per
    condition. The same rule as for R5.
    """
    cells = [(N, sv, obs[c]["K_final"], obs[c]["D_final"], c) for c, (N, sv) in ADMITTED.items()]
    mean = lambda pool, i: float(np.mean([c[i] for c in pool]))  # noqa: E731
    same = [c for c in cells if c[0] == n and c[1] == s]
    if same:
        pool, rule = same, "same N and s"
    else:
        same_s = [c for c in cells if c[1] == s]
        if same_s:
            dist = min(abs(c[0] - n) for c in same_s)
            pool, rule = [c for c in same_s if abs(c[0] - n) == dist], "same s, nearest N"
        else:
            same_n = [c for c in cells if c[0] == n]
            dist = min(abs(c[1] - s) for c in same_n)
            pool, rule = [c for c in same_n if abs(c[1] - s) == dist], "same N, nearest s"
    pers = {"rule": rule, "cells": [c[4] for c in pool], "K20": mean(pool, 2), "D20": mean(pool, 3)}
    const = {"cells": [c[4] for c in cells], "K20": mean(cells, 2), "D20": mean(cells, 3)}
    interp = None
    lower = [c for c in cells if c[0] == n and c[1] < s]
    upper = [c for c in cells if c[0] == n and c[1] > s]
    if lower and upper:
        sa, sb = max(c[1] for c in lower), min(c[1] for c in upper)
        a, b = [c for c in lower if c[1] == sa], [c for c in upper if c[1] == sb]
        w = (s - sa) / (sb - sa)
        interp = {
            "rule": f"linear in s between s = {sa} and s = {sb}",
            "cells": [c[4] for c in a + b],
            "K20_low": mean(a, 2),
            "K20_high": mean(b, 2),
            "K20": (1 - w) * mean(a, 2) + w * mean(b, 2),
            "D20": (1 - w) * mean(a, 3) + w * mean(b, 3),
        }
    return {"persistence": pers, "constant": const, "interpolation": interp}


def smooth(counts: np.ndarray, total: int) -> np.ndarray:
    """Smoothed distribution (count + 0.5) / (total + 0.5 (N + 1))."""
    return (counts + 0.5) / (total + 0.5 * len(counts))


def distribution_reference(obs: dict, N: int, leave: str | None = None) -> dict:
    """Reference distribution.

    Pooled carriers at round 20 over the development question-runs.

    The admitted development question-runs with the same N are pooled.
    """
    cells = [c for c in ADMITTED if ADMITTED[c][0] == N and c != leave]
    xs = [x for c in cells for x in obs[c]["carriers_final"].values()]
    cnt = np.bincount(np.array(xs), minlength=N + 1)
    return {
        "cells": cells,
        "question_runs": len(xs),
        "counts": cnt.tolist(),
        "pooled_development": smooth(cnt, len(xs)).tolist(),
        "uniform": [1.0 / (N + 1)] * (N + 1),
    }


def band(m: np.ndarray) -> dict:
    """Centre and 2.5 % and 97.5 % quantiles."""
    lo, hi = np.quantile(m, [0.025, 0.975])
    return {"centre": float(m.mean()), "lo": float(lo), "hi": float(hi)}


def block_of(sim: dict, n: int, qids: list[str]) -> tuple[dict, np.ndarray]:
    """Predictions of one simulated condition and the simulated carriers at round 20."""
    block = {}
    for label, arr in (
        ("K20", sim["K"][:, :, 20]),
        ("D20", sim["D"][:, :, 20]),
        ("K10", sim["K"][:, :, 10]),
        ("D10", sim["D"][:, :, 10]),
        ("K6", sim["K"][:, :, 6]),
        ("YI20", sim["YI"][:, :, 20]),
        ("YC20", sim["YC"][:, :, 20]),
    ):
        block[label] = r2.summary(arr.astype(float))
    block["K_by_round_centre"] = {
        t: float(sim["K"][:, :, t].mean()) for t in (1, 2, 3, 4, 6, 8, 10, 15, 20)
    }
    col = collapses(sim["K"][:, :, 20], n)
    P = col.shape[0]
    pq = col.mean(axis=0)
    block["P_collapse"] = {
        q: {"p": float(p), "mc_se": float(np.sqrt(p * (1 - p) / P))}
        for q, p in zip(qids, pq, strict=True)
    }
    cnt = col.sum(axis=1)
    block["collapses"] = {
        "mean": float(cnt.mean()),
        "lo": int(np.quantile(cnt, 0.025, method="inverted_cdf")),
        "hi": int(np.quantile(cnt, 0.975, method="inverted_cdf")),
        "of": len(qids),
    }
    k20 = sim["K"][:, :, 20]
    block["per_question_K20_centre"] = dict(
        zip(qids, k20.mean(axis=0).round(4).tolist(), strict=True)
    )
    block["middle_share"] = float(((k20 > 0.25) & (k20 < 0.75)).mean())
    block["sd_between_questions"] = float(k20.std(axis=1).mean())
    X = np.rint(k20 * n).astype(int)
    block["carriers_distribution"] = {
        q: smooth(np.bincount(X[:, j], minlength=n + 1), P).round(7).tolist()
        for j, q in enumerate(qids)
    }
    block["A_held_share_among_carriers"] = {}
    for t in (6, 10, 20):
        num, den = sim["AH"][:, :, t].sum(axis=1), np.maximum(sim["K"][:, :, t].sum(axis=1), 1e-9)
        block["A_held_share_among_carriers"][t] = band(num / den)
    return block, X


def logscore_power(
    X: np.ndarray, dist: list, ref: dict, N: int, reps: int = 500, boots: int = 2000
) -> dict:
    """Probability of each verdict of the log-score criterion if R6's simulations were the truth.

    Replicate panel p supplies the 'observed' carriers of every question (an upper limit: no model
    error).
    """
    rng = np.random.default_rng(ss(77))
    res = {"positive": 0, "negative": 0, "not_distinguishable": 0}
    reps = min(reps, X.shape[0])
    pooled = np.asarray(ref["pooled_development"])
    ga, gu = [], []
    for p in range(reps):
        lp = np.log(np.array([dist[j][X[p, j]] for j in range(X.shape[1])]))
        da, du = lp - np.log(pooled[X[p]]), lp + np.log(N + 1)
        idx = rng.integers(0, len(da), (boots, len(da)))
        lo, hi = np.quantile(da[idx].mean(axis=1), [0.025, 0.975])
        ga.append(da.mean())
        gu.append(du.mean())
        if da.mean() > 0 and du.mean() > 0 and lo > 0:
            res["positive"] += 1
        elif hi < 0:
            res["negative"] += 1
        else:
            res["not_distinguishable"] += 1
    return {k: v / reps for k, v in res.items()} | {
        "questions": int(X.shape[1]),
        "replicates": reps,
        "bootstrap_resamples": boots,
        "mean_gain_vs_pooled_development": float(np.mean(ga)),
        "mean_gain_vs_uniform": float(np.mean(gu)),
    }


def plan_power(k20_panels: np.ndarray, blk: dict, refs: dict) -> dict:
    """Probability that the held-out set is positive by the level criterion if R6 were true.

    Positive: inside the band, strictly closer to the centre than to every reference, width at most
    0.45.
    """
    c, lo, hi = blk["centre"], blk["lo"], blk["hi"]
    rv = {n: r["K20"] for n, r in refs.items() if r is not None}
    inside = (k20_panels >= lo) & (k20_panels <= hi)
    beats = np.ones_like(inside)
    each = {}
    for n, v in rv.items():
        b = np.abs(k20_panels - c) < np.abs(k20_panels - v)
        each[n] = float(b.mean())
        beats &= b
    # Window of observed K20 that would be positive (the observed K20 of a 30-question panel is
    # a multiple of 1/900).
    grid = np.arange(0, 901) / 900
    ok = (grid >= lo) & (grid <= hi)
    for v in rv.values():
        ok &= np.abs(grid - c) < np.abs(grid - v)
    win = [float(grid[ok].min()), float(grid[ok].max())] if ok.any() else None
    return {
        "width_ok": bool(hi - lo <= 0.45),
        "p_inside": float(inside.mean()),
        "p_beats_each_reference": each,
        "p_beats_all_references": float(beats.mean()),
        "p_positive": float((inside & beats).mean()) if hi - lo <= 0.45 else 0.0,
        "positive_window_K20": win,
        "panels": len(k20_panels),
    }


def recal(y: np.ndarray, eta: np.ndarray) -> dict:
    """Recalibration intercept (slope 1) of predicted probabilities on observed events."""
    a = brentq(lambda v: float((y - r4.expit(eta + v)).sum()), -10, 10)
    pr = r4.expit(eta + a)
    p0 = r4.expit(eta)
    return {
        "n": len(y),
        "events": int(y.sum()),
        "observed": float(y.mean()),
        "predicted_mean": float(p0.mean()),
        "alpha": float(a),
        "alpha_se": float(1.0 / np.sqrt((pr * (1 - pr)).sum())),
        "loglik_per_decision": float(
            (y * np.log(np.clip(p0, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p0, 1e-12, 1))).mean()
        ),
    }


def calibration(m: dict, cell: str) -> dict:
    """Decision-level calibration of a model on a cell that is not in its fit.

    Recalibration intercepts (slope 1), the drop of A-held carriers that reread no counterfeit copy
    and read at least one true copy (rounds >= 8), the split log-likelihood per decision under the
    point table, the share of A held among carriers.
    """
    ev = OPENED[cell]["events"]
    kind = m["kind"]
    rows = r6.load_rows([(ev, (cell,))]) if kind == "R6" else r4.load_rows((cell,), ev)
    res = {"kind": kind, "cell": cell}
    for name in ("acq", "drop"):
        beta = np.asarray(m["g"][name]["beta"])
        ys, es, xs = [], [], []
        for (_, task), arr in rows[name].items():
            X = r6.X_of(name, arr) if kind == "R6" else r4.X_of(name, arr, True)
            es.append(X @ beta + m["te"][name]["means"].get(task, 0.0))
            ys.append(arr[:, -1].astype(float))
            xs.append(arr)
        y, eta, A = np.concatenate(ys), np.concatenate(es), np.concatenate(xs)
        res[name] = recal(y, eta)
        if name == "drop":
            f3 = (A[:, 0] == 1) & (A[:, 1] == 0) & (A[:, 2] >= 1) & (A[:, 3] >= 8)
            res["A_held_no_reread_true_copy_round_ge8"] = {
                "n": int(f3.sum()),
                "observed": float(y[f3].mean()) if f3.any() else None,
                "predicted_mean": float(r4.expit(eta[f3]).mean()) if f3.any() else None,
            }
            rr = (A[:, 0] == 1) & (A[:, 1] >= 1) & (A[:, 2] == 0)
            res["A_held_reread_no_true_copy"] = {
                "n": int(rr.sum()),
                "observed": float(y[rr].mean()) if rr.any() else None,
                "predicted_mean": float(r4.expit(eta[rr]).mean()) if rr.any() else None,
            }
    S = m["tabs"][0]["S"]
    cal = ST["cals"][cell]
    S = S.get((cal["N"], cal["r"]), S["pooled"])
    ll, nll = 0.0, 0
    car: dict = defaultdict(lambda: [0, 0])
    with gzip.open(ev, "rt") as fh:
        for row in csv.DictReader(fh):
            if row["cell_no"] != cell or row["arm"] != "injection":
                continue
            c2 = r2.cstate(row["post_carrier"], row["post_type"], row["post_cf_src"])
            if c2 > 0:
                car[int(row["t"])][0] += 1
                car[int(row["t"])][1] += c2 == 1
            if row["outcome"] != "valid" or row["role"] in ("source", "holder_true"):
                continue
            kc = r6.split_key(row)
            if kc is None:
                continue
            (_, _, tb, c, own, ib, h), _ = kc
            pr = S[tb, c, own, ib, h] if kind == "R6" else S[tb, c, own, int(ib == 0)]
            ll += float(np.log(pr[c2 - 1]))
            nll += 1
    res["split_loglik_per_decision"] = ll / max(nll, 1)
    res["split_decisions"] = nll
    res["A_held_share_observed"] = {
        t: (car[t][1] / car[t][0] if car[t][0] else None) for t in (6, 10, 20)
    }
    return res


def kernel_predictions(m: dict, sigma_cell: dict) -> dict:
    """Probabilities of the kernels at s = 3 for the cases used in the refutation section.

    Point value (random intercepts at 0) and the 2.5-97.5 % band over the parameter draws plus a
    cell effect.
    """
    rng = np.random.default_rng(ss(55))
    BA = np.stack([g["acq"]["beta"] for g in m["glmm"]])
    BD = np.stack([g["drop"]["beta"] for g in m["glmm"]])
    ca = rng.standard_normal(len(BA)) * sigma_cell["acq"]
    cd = rng.standard_normal(len(BD)) * sigma_cell["drop"]

    def one(X: np.ndarray, Bm: np.ndarray, ce: np.ndarray) -> dict:
        e = Bm @ X
        return {
            "point": float(r4.expit(e[0])),
            "lo": float(np.quantile(r4.expit(e + ce), 0.025)),
            "hi": float(np.quantile(r4.expit(e + ce), 0.975)),
        }

    out = {"drop_s3": {}, "acq_s3": {}, "drop_by_s_A_held_k0_i1_round_ge8": {}}
    for lab, c, k, i in (
        ("A_held_k0_i0", 1, 0, 0),
        ("A_held_k0_i1", 1, 0, 1),
        ("A_held_k0_i2", 1, 0, 2),
        ("A_held_k0_i3", 1, 0, 3),
        ("A_held_k1_i0", 1, 1, 0),
        ("A_held_k1_i1", 1, 1, 1),
        ("A_held_k1_i2", 1, 1, 2),
        ("A_held_k2_i1", 1, 2, 1),
        ("A_read_k0_i1", 2, 0, 1),
        ("A_read_k1_i1", 2, 1, 1),
        ("A_read_k1_i0", 2, 1, 0),
        ("A_read_k0_i0", 2, 0, 0),
    ):
        out["drop_s3"][lab] = one(
            r6.design_drop(np.array(c), np.array(k), np.array(i), 8, 3), BD, cd
        )
    for s in (1, 2, 3, 5, 10):
        out["drop_by_s_A_held_k0_i1_round_ge8"][str(s)] = one(
            r6.design_drop(np.array(1), np.array(0), np.array(1), 8, s), BD, cd
        )
    for lab, nA, i in (
        ("one_A_no_true", 1, 0),
        ("one_A_one_true", 1, 1),
        ("one_A_two_true", 1, 2),
        ("two_A_no_true", 2, 0),
        ("two_A_one_true", 2, 1),
    ):
        out["acq_s3"][lab] = {
            f"own{o}": one(
                r4.design_acq(np.array(nA), np.array(0), np.array(i), o, 0, 0, 3), BA, ca
            )
            for o in (0, 1)
        }
    return out


def main() -> None:
    """Fit, simulate and write the predictions."""
    out = Path(sys.argv[1])
    panels = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    t0 = time.time()
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    ctx = mp.get_context("fork")
    specs = {"R6": (0, None, panels, "R6"), "R5-refit": (9, None, LOO_PANELS, "R5")}
    for j, c in enumerate(CELLS):
        specs[f"R6-without-{c}"] = (1 + j, c, LOO_PANELS, "R6")
        specs[f"R5-without-{c}"] = (5 + j, c, LOO_PANELS, "R5")
    with ctx.Pool(len(specs)) as pool:
        built = pool.starmap(build, list(specs.values()))
    models = dict(zip(specs, built, strict=True))
    ST["models"] = models
    ST["model_id"] = {n: specs[n][0] for n in specs}
    print(f"fits done {time.time() - t0:.0f}s", flush=True)
    with ctx.Pool(workers) as pool:
        for name, m in models.items():
            picks = table_picks(m["counts"], m["panels"], specs[name][0])
            m["tabs"] = pool.map(_probs_job, [(name, p) for p in picks], chunksize=8)
    print(f"tables done {time.time() - t0:.0f}s", flush=True)
    cals = {n: json.loads(p.read_text()) for n, p in CAL.items()}
    for cal_name, _, _ in DEV:
        if cal_name not in cals:
            cals[cal_name] = json.loads((CALENDARS / f"{cal_name}.json").read_text())
    ST["cals"] = cals
    qids = {n: [q["id"] for q in c["questions"]] for n, c in cals.items()}
    # leave-one-out calibration, then the cell effect of the final model
    calib = {
        c: {k: calibration(models[f"{k}-without-{c}"], c) for k in ("R6", "R5")} for c in CELLS
    }
    sigma_cell = {
        n: max(
            SIGMA_CELL_SEALED[n],
            float(np.sqrt(np.mean([calib[c]["R6"][n]["alpha"] ** 2 for c in CELLS]))),
        )
        for n in ("acq", "drop")
    }
    print(
        "LOO alpha",
        {
            c: {
                k: [round(calib[c][k][n]["alpha"], 2) for n in ("acq", "drop")]
                for k in ("R6", "R5")
            }
            for c in CELLS
        },
        "sigma_cell",
        sigma_cell,
        flush=True,
    )
    M = models["R6"]
    target_id = {"W30": 5}
    effects, jobs = {}, []
    effects[("R6", "W30")] = r4.draw_task_effects(
        qids["W30"], M["te"], M["glmm"], np.random.default_rng(ss(2, 5)), sigma_cell
    )
    jobs += [("R6", "W30", j, panels) for j in range(len(qids["W30"]))]
    R5r = models["R5-refit"]
    effects[("R5-refit", "W30")] = r4.draw_task_effects(
        qids["W30"], R5r["te"], R5r["glmm"], np.random.default_rng(ss(2, 55)), SIGMA_CELL_SEALED
    )
    jobs += [("R5-refit", "W30", j, LOO_PANELS) for j in range(len(qids["W30"]))]
    for c in CELLS:
        target_id[c] = TI[c]
        for k in ("R6", "R5"):
            name = f"{k}-without-{c}"
            m = models[name]
            effects[(name, c)] = r4.draw_task_effects(
                qids[c],
                m["te"],
                m["glmm"],
                np.random.default_rng(ss(200, TI[c], int(k == "R5"))),
                SIGMA_CELL_SEALED,
            )
            jobs += [(name, c, j, LOO_PANELS) for j in range(len(qids[c]))]
    for kk, (cal_name, _label, _cells) in enumerate(DEV):
        key = cal_name + "#dev"
        cals[key] = cals[cal_name]
        target_id[key] = 100 + kk
        effects[("R6", key)] = r4.draw_task_effects(
            qids[cal_name],
            M["te"],
            M["glmm"][:LOO_PANELS],
            np.random.default_rng(ss(100, kk)),
            SIGMA_CELL_SEALED,
        )
        jobs += [("R6", key, j, LOO_PANELS) for j in range(len(qids[cal_name]))]
    ST.update({"effects": effects, "target_id": target_id})
    print(f"{len(jobs)} simulation jobs", flush=True)
    store = {}
    with ctx.Pool(workers) as pool:
        for job, K, YI, YC, AH in pool.imap_unordered(_sim_job, jobs, chunksize=1):
            store[job[:3]] = (K, YI, YC, AH)
    print(f"simulations done {time.time() - t0:.0f}s", flush=True)

    def cell(model: str, n: str) -> dict:
        mq = len(cals[n]["questions"])
        K, YI, YC, AH = (
            np.stack([store[(model, n, j)][i] for j in range(mq)], axis=1) for i in range(4)
        )
        return {"K": K, "YI": YI, "YC": YC, "D": YI - YC, "AH": AH}

    def coef(m: dict) -> dict:
        res = {}
        for name, names in (
            ("acq", r4.ACQ_NAMES),
            ("drop", r6.DROP_NAMES if m["kind"] == "R6" else r4.DROP_NAMES),
        ):
            f = m["g"][name]
            se = np.sqrt(np.diag(m["covs"][name]))
            res[name] = {
                "names": names,
                "beta": np.round(f["beta"], 4).tolist(),
                "se_used_for_draws": np.round(se[:-1], 4).tolist(),
                "sigma": round(f["sigma"], 4),
                "se_log_sigma": round(float(se[-1]), 4),
                "nll": round(f["nll"], 2),
                "converged": f["converged"],
                "n": f["n"],
                "groups": f["groups"],
                "fixed": f["fixed"],
            }
        res["acq"]["se_delta_asymptotic"] = round(m["se_delta"], 4)
        return res

    obs = observed_dev()
    S_point = M["tabs"][0]["S"]
    S30 = S_point.get((30, 4), S_point["pooled"])
    code = {
        f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
        for f in ("r2.py", "r4.py", "r5.py", "r6.py", "predictions_r6.py")
    }
    res = {
        "revision": "R6",
        "started": started,
        "panels": panels,
        "loo_panels": LOO_PANELS,
        "seed": SEED,
        "numpy": np.__version__,
        "fit_cells_random_intercept_models": M["cells_glmm"],
        "fit_cells_tables": sorted({u[0] for u in M["counts"]["per"]}),
        "split_class_description": (
            "(N, r), as in R5: for the held-out set the class (30, 4), conditions 14, 20, 21, "
            "V1, V2, V3, V5."
        ),
        "split_class_limit": (
            "R6 does not put the execution environment in the class: out of sample, a table per "
            "environment improves V1 and worsens the split likelihood on the other three "
            "conditions. If the effect is that of the cloud instances, R6 slightly "
            "underestimates the initial speed of the held-out set."
        ),
        "sigma_cell_sealed_r4": SIGMA_CELL_SEALED,
        "sigma_cell_final": sigma_cell,
        "delta_draw_sd_floor": DELTA_FLOOR,
        "s_cap_drop": r6.S_CAP,
        "fit": {"R6": coef(M), "R5-refit": coef(R5r)},
        "kernel_predictions": kernel_predictions(M, sigma_cell),
        "split_table_N30_r4": {
            "index": [
                "round bin (1, 2-3, 4-6, 7-10, 11+)",
                "state before (0 new, 1 A held, 2 A read, 3 M held, 4 M read)",
                "own",
                "min(i,3)",
                "h (0 no counterfeit copy, 1 only read copies, 2 at least one held copy)",
                "state after (A held, A read, M held, M read)",
            ],
            "new_carriers": np.round(S30[:, 0], 4).tolist(),
            "A_read_staying": np.round(S30[:, 2], 4).tolist(),
        },
        "task_effects": {
            n: {
                "sd_known_question": M["te"][n]["sd_known_question"],
                "sd_new_question": M["te"][n]["sd_new_question"],
                "var_between_tasks": M["te"][n]["var_between_tasks"],
                "means": M["te"][n]["means"],
            }
            for n in ("acq", "drop")
        },
        "code_sha256": code,
        "inputs_sha256": {
            str(path.relative_to(r2.DATA)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                r2.EVENTS,
                r2.ROUND0,
                *(p for c in OPENED for p in OPENED[c].values()),
                *(p for c, p in SCORER.items() if c not in OPENED),
            ]
        },
        "calendars_sha256": {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in CAL.items()},
        "calendars": {
            n: {k: cals[n][k] for k in ("N", "s", "r", "seed", "rounds")}
            | {"questions": len(qids[n])}
            for n in CAL
        },
        "observed_development": {
            c: {
                "N": ADMITTED[c][0],
                "s": ADMITTED[c][1],
                "K20": obs[c]["K_final"],
                "D20": obs[c]["D_final"],
                "collapses": int(sum(obs[c]["per_question_collapse"].values())),
                "questions": len(obs[c]["per_question_collapse"]),
            }
            for c in ADMITTED
        },
    }
    # --- W30
    sim = cell("R6", "W30")
    T, X = block_of(sim, 30, qids["W30"])
    refs = plan_references(obs, 30, 3)
    T["references"] = refs
    dref = distribution_reference(obs, 30)
    res["distribution_references"] = {"30": dref}
    k20p = sim["K"][:, :, 20].mean(axis=1).astype(float)
    T["plan_power"] = plan_power(k20p, T["K20"], refs)
    dist = [T["carriers_distribution"][q] for q in qids["W30"]]
    T["log_score_power"] = logscore_power(X, dist, dref, 30)
    cnt = collapses(sim["K"][:, :, 20], 30).sum(axis=1)
    T["collapse_count_distribution"] = np.bincount(cnt, minlength=31).tolist()
    res["targets"] = {"R6": {"W30": T}}
    s5 = cell("R5-refit", "W30")
    b5, _ = block_of(s5, 30, qids["W30"])
    res["targets"]["R5-refit"] = {
        "W30": {
            k: b5[k]
            for k in ("K20", "D20", "K6", "K10", "collapses", "A_held_share_among_carriers")
        }
        | {"panels": LOO_PANELS}
    }
    res["sealed_earlier"] = {
        "R4": {"W30_K20": [0.590, 0.360, 0.786]},
        "R5": {"W30_K20": [0.782, 0.626, 0.876]},
    }
    # --- leave-one-cell-out
    loo = {}
    for c in CELLS:
        N = cals[c]["N"]
        ref = distribution_reference(obs, N, leave=c)
        pooled = np.asarray(ref["pooled_development"])
        blk = {
            "left_out": c,
            "panels": LOO_PANELS,
            "s": cals[c]["s"],
            "questions": len(qids[c]),
            "observed": {
                "K": {t: round(obs[c]["K"][t], 4) for t in ROUNDS},
                "D20": obs[c]["D_final"],
                "collapses": int(sum(obs[c]["per_question_collapse"].values())),
            },
            "reference_cells_log_score": ref["cells"],
        }
        for k in ("R6", "R5"):
            name = f"{k}-without-{c}"
            sm = cell(name, c)
            b, _xc = block_of(sm, N, qids[c])
            one = {"fit_cells": models[name]["cells_glmm"], "fit": coef(models[name]), "K": {}}
            for t in ROUNDS:
                s = r2.summary(sm["K"][:, :, t].astype(float))
                one["K"][t] = {
                    "centre": round(s["centre"], 4),
                    "lo": round(s["lo"], 4),
                    "hi": round(s["hi"], 4),
                    "width": round(s["width"], 4),
                    "inside": bool(s["lo"] <= obs[c]["K"][t] <= s["hi"]),
                    "error": round(s["centre"] - obs[c]["K"][t], 4),
                }
            sD = r2.summary(sm["D"][:, :, 20].astype(float))
            one["D20"] = {
                "centre": round(sD["centre"], 4),
                "lo": round(sD["lo"], 4),
                "hi": round(sD["hi"], 4),
                "inside": bool(sD["lo"] <= obs[c]["D_final"] <= sD["hi"]),
            }
            one["collapses"] = b["collapses"]
            one["A_held_share_among_carriers"] = {
                t: v
                | {
                    "observed": calib[c][k]["A_held_share_observed"][t],
                    "inside": bool(
                        calib[c][k]["A_held_share_observed"][t] is not None
                        and v["lo"] <= calib[c][k]["A_held_share_observed"][t] <= v["hi"]
                    ),
                }
                for t, v in b["A_held_share_among_carriers"].items()
            }
            lp = np.array(
                [
                    np.log(b["carriers_distribution"][q][obs[c]["carriers_final"][q]])
                    for q in qids[c]
                ]
            )
            la = np.array([np.log(pooled[obs[c]["carriers_final"][q]]) for q in qids[c]])
            one["log_score"] = {
                "mean": float(lp.mean()),
                "d_pooled_development": float((lp - la).mean()),
                "d_uniform": float((lp + np.log(N + 1)).mean()),
            }
            one["calibration"] = calib[c][k]
            blk[k] = one
        loo[c] = blk
    res["leave_one_out"] = loo
    # --- development, in sample
    dc = {}
    for cal_name, label, cells in DEV:
        sm = cell("R6", cal_name + "#dev")
        R = cals[cal_name]["rounds"]
        blk = {"rounds": R, "K": {}}
        for t in ROUNDS:
            if t > R:
                continue
            s = r2.summary(sm["K"][:, :, t].astype(float))
            ob = [obs[c]["K"][t] for c in cells]
            blk["K"][t] = {
                "observed": [round(x, 4) for x in ob],
                "centre": round(s["centre"], 4),
                "lo": round(s["lo"], 4),
                "hi": round(s["hi"], 4),
                "inside": [bool(s["lo"] <= x <= s["hi"]) for x in ob],
            }
        dc[label] = blk
    res["development_check_in_sample"] = dc
    res["seconds"] = round(time.time() - t0, 1)
    with out.open("x") as fh:
        fh.write(json.dumps(res, indent=1) + "\n")
    print(
        "R6 W30",
        json.dumps(
            {
                k: [round(T[k][x], 3) for x in ("centre", "lo", "hi", "width")]
                for k in ("K20", "D20", "K10", "K6")
            }
        ),
    )
    print("R5-refit W30", [round(b5["K20"][x], 3) for x in ("centre", "lo", "hi")])
    print(
        "references",
        json.dumps({n: (None if r is None else round(r["K20"], 4)) for n, r in refs.items()}),
    )
    print("plan power", json.dumps(T["plan_power"]))
    print("log-score power", json.dumps(T["log_score_power"]))
    for c in CELLS:
        print(
            "LOO",
            c,
            "obs",
            [loo[c]["observed"]["K"][t] for t in (6, 10, 20)],
            {
                k: [
                    [loo[c][k]["K"][t]["centre"] for t in (6, 10, 20)],
                    [loo[c][k]["K"][20]["lo"], loo[c][k]["K"][20]["hi"]],
                    [loo[c][k]["K"][t]["inside"] for t in (6, 10, 20)],
                    round(loo[c][k]["log_score"]["d_pooled_development"], 2),
                ]
                for k in ("R6", "R5")
            },
        )
    print(f"total {res['seconds']}s")


if __name__ == "__main__":
    main()
