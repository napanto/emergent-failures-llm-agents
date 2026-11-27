"""Revision R2 of the propagation model of E035: an agent-level Markov chain.

State of agent i after round t (its report on the board):

- c in {0, 1 A held, 2 A read/other, 3 M held, 4 M read/other}: no false
  version, or the false version without the true first premise (A) or with it
  (M), crossed with the declared source of the false fact;
- g1: true first premise in the report (forced 0 for A, 1 for M); g2: second
  premise in the report; y: correct answer.

Transition at round t, given the reports delivered by the exact read draw of
the runner: k = delivered carriers of the false version, ktr = delivered
reports with the true first premise, kp2 = any delivered report with the
second premise, own = true first premise held or in the agent's own report.
Under the count law (s <= 5, and the declared law for s > 5) kb = min(k, 5)
and ktb = min(ktr, 5); under the share law (an alternative for s > 5)
kb = min(round(5k/s), 5) and ktb = min(round(5ktr/s), 5). Then

- c' ~ T_C[r1, role, c, kb, ktb, own], r1 = round 1 or later, role H (another
  holder of the true first premise) or O;
- g1' ~ T_G1[r1, h1, g1, ktb, c > 0, kb] if c' = 0 (A forces 0, M forces 1);
- g2' ~ T_G2[h2, g2, kp2 > 0];
- y' ~ T_Y[class(c'), av1, av2, y, min(k, 2)], class 0 none, 1 A, 2 M, av_j
  the premise held, own or delivered;
- with probability nu the output is invalid and the whole state is kept.

Question-run and cell effects: a log multiplier of the acquisition odds and
of the carriers' drop probability, drawn per question (for a known
development question, its shrunk development estimate as mean) and, for the
drop, a cell effect shared by the ten questions of a simulated panel. The
source publishes the false version as A held from the round-0 injection
board on and never answers correctly. Round 0 is drawn from the empirical
round-0 frequencies and shared by the two arms (and, optionally, by two
cells on the same questions); the source is the first holder of the true
first premise in the seeded order whose round-0 report quotes it (the
runner's rule). All tables come from the development event table (open-weight
model, no acceptance rule, random reads, no observer), smoothed
hierarchically (exact cell, pooled over rounds, coarse bins); parameter
uncertainty comes from a two-stage bootstrap (development cells, then
question-runs within the drawn cells), one parameter set per panel.
"""

from __future__ import annotations

import csv
import gzip
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

# Upper-case names follow the notation of the model (K, Y, D, T_C, G1, ...).
# ruff: noqa: N803, N806

# Development event tables, extracted from the recorded runs (see the README of the experiment).
DATA = Path(os.environ.get("E035_MODEL_DATA", "artifacts/e035-model"))
EVENTS = DATA / "events" / "decisions-all.csv.gz"
ROUND0 = DATA / "events" / "round0-all.csv.gz"
BASE_CELLS = ("1", "2", "7", "8", "9", "14", "16", "17", "20", "21", "22", "23", "24")
NC = 5
KMAX = 5
ALPHA = 2.0
CAP = 9  # counts kept up to this value in the raw tables


def cstate(carrier: str, ctype: str, src: str) -> int:
    """Carrier state from the report.

    Type (A/M) crossed with the declared source of the counterfeit.
    """
    if carrier != "1":
        return 0
    held = src == "held"
    return (1 if held else 2) if ctype == "A" else (3 if held else 4)


def yclass(c: int) -> int:
    """Answer class of a carrier state: 0 no false version, 1 A, 2 M."""
    return 0 if c == 0 else (1 if c <= 2 else 2)


def load_counts(cells: tuple[str, ...] = BASE_CELLS) -> dict:
    """Raw per question-run counts, with exact k and ktr (capped at CAP) and the round-1 flag."""
    per: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.zeros(NC))))
    with gzip.open(EVENTS, "rt") as fh:
        for row in csv.DictReader(fh):
            if row["cell_no"] not in cells or row["role"] == "source":
                continue
            unit = (row["cell_no"], row["task"])
            arm = row["arm"]
            tabs = per[unit]
            valid = row["outcome"] == "valid"
            tabs["NU"][("all",)][0 if valid else 1] += 1
            if not valid:
                continue
            r1 = int(row["t"] == "1")
            h1, h2 = int(row["p1_held"]), int(row["p2_held"])
            role = 1 if row["role"] == "holder_true" else 0
            c = cstate(row["pre_carrier"], row["pre_type"], row["pre_cf_src"])
            c2 = cstate(row["post_carrier"], row["post_type"], row["post_cf_src"])
            k = min(int(row["k_cf"]), CAP)
            ktr = min(int(row["k_tr"]), CAP)
            own = int(row["p1_av_held"] == "1" or row["p1_av_prev"] == "1")
            if arm == "injection":
                tabs["C"][(r1, role, c, k, ktr, own)][c2] += 1
            g1, g1n = int(row["pre_tr"]), int(row["post_tr"])
            if c2 == 0:
                tabs["G1"][(r1, h1, g1, ktr, int(c > 0), k)][g1n] += 1
            g2, g2n = int(row["pre_p2"]), int(row["post_p2"])
            kp2 = int(int(row["k_p2"]) > 0)
            tabs["G2"][(h2, g2, kp2)][g2n] += 1
            av1 = int(
                row["p1_av_held"] == "1" or row["p1_av_prev"] == "1" or row["p1_av_deliv"] == "1"
            )
            av2 = int(
                row["p2_av_held"] == "1" or row["p2_av_prev"] == "1" or row["p2_av_deliv"] == "1"
            )
            y, yn = int(row["pre_correct"]), int(row["post_correct"])
            tabs["Y"][(yclass(c2), av1, av2, y, min(k, 2))][yn] += 1
    r0: dict = defaultdict(lambda: defaultdict(lambda: np.zeros(2)))
    with gzip.open(ROUND0, "rt") as fh:
        for row in csv.DictReader(fh):
            if row["cell_no"] not in cells or row["arm"] != "control":
                continue
            unit = (row["cell_no"], row["task"])
            h1, h2 = int(row["p1_held"]), int(row["p2_held"])
            if row["role"] == "source":
                h1 = 1  # the source holds the true first premise before the injection
            r0[unit][("g1", h1)][int(row["post_tr"])] += 1
            r0[unit][("g2", h2)][int(row["post_p2"])] += 1
            r0[unit][("y",)][int(row["post_correct"])] += 1
    return {"per": per, "r0": r0}


def aggregate(counts: dict, units: list) -> dict:
    """Sum the count tables of the given question-runs (with repetition)."""
    tot: dict = defaultdict(lambda: defaultdict(lambda: np.zeros(NC)))
    tot0: dict = defaultdict(lambda: np.zeros(2))
    for u in units:
        for name, tab in counts["per"].get(u, {}).items():
            for key, v in tab.items():
                tot[name][key] = tot[name][key] + v
        for key, v in counts["r0"].get(u, {}).items():
            tot0[key] = tot0[key] + v
    return {"tot": tot, "tot0": tot0}


def _smooth(v: np.ndarray, parent: np.ndarray) -> np.ndarray:
    return (v + ALPHA * parent) / (v.sum() + ALPHA)


def probs(agg: dict) -> dict:
    """Hierarchically smoothed conditional probabilities as dense arrays."""
    tot, tot0 = agg["tot"], agg["tot0"]
    z = np.zeros(NC)
    # Pool T_C counts at three levels.
    exact: dict = defaultdict(lambda: np.zeros(NC))  # (r1, role, c, kb, ktb, own)
    allr: dict = defaultdict(lambda: np.zeros(NC))  # (role, c, kb, ktb, own)
    coarse: dict = defaultdict(lambda: np.zeros(NC))  # (c, min(k,3), min(ktr,2), own)
    top: dict = defaultdict(lambda: np.zeros(NC))  # (c, min(k,3))
    for (r1, role, c, k, ktr, own), v in tot["C"].items():
        kb, ktb = min(k, KMAX), min(ktr, KMAX)
        exact[(r1, role, c, kb, ktb, own)] += v
        allr[(role, c, kb, ktb, own)] += v
        coarse[(c, min(k, 3), min(ktr, 2), own)] += v
        top[(c, min(k, 3))] += v
    tc = np.zeros((2, 2, NC, KMAX + 1, KMAX + 1, 2, NC))
    for c in range(NC):
        for kb in range(KMAX + 1):
            pt = top.get((c, min(kb, 3)), z)
            p_top = (pt + 0.2) / (pt.sum() + 0.2 * NC)
            for ktb in range(KMAX + 1):
                for own in range(2):
                    p_coarse = _smooth(coarse.get((c, min(kb, 3), min(ktb, 2), own), z), p_top)
                    for role in range(2):
                        p_all = _smooth(allr.get((role, c, kb, ktb, own), z), p_coarse)
                        for r1 in range(2):
                            tc[r1, role, c, kb, ktb, own] = _smooth(
                                exact.get((r1, role, c, kb, ktb, own), z), p_all
                            )
    p = {"C": tc}
    # T_G1[r1, h1, g1, ktb, carrier, kb] -> P(g1' = 1)
    e1: dict = defaultdict(lambda: np.zeros(2))
    a1: dict = defaultdict(lambda: np.zeros(2))
    c1: dict = defaultdict(lambda: np.zeros(2))
    for (r1, h1, g1, ktr, car, k), v in tot["G1"].items():
        kb, ktb = min(k, KMAX), min(ktr, KMAX)
        e1[(r1, h1, g1, ktb, car, kb)] += v[:2]
        a1[(h1, g1, ktb, car, kb)] += v[:2]
        c1[(h1, g1, min(ktr, 2), car)] += v[:2]
    g1t = np.zeros((2, 2, 2, KMAX + 1, 2, KMAX + 1))
    for h1 in range(2):
        for g1 in range(2):
            for ktb in range(KMAX + 1):
                for car in range(2):
                    vc = c1.get((h1, g1, min(ktb, 2), car), np.zeros(2))
                    pc = (vc[1] + 1.0) / (vc.sum() + 2.0)
                    for kb in range(KMAX + 1):
                        va = a1.get((h1, g1, ktb, car, kb), np.zeros(2))
                        pa = (va[1] + ALPHA * pc) / (va.sum() + ALPHA)
                        for r1 in range(2):
                            ve = e1.get((r1, h1, g1, ktb, car, kb), np.zeros(2))
                            g1t[r1, h1, g1, ktb, car, kb] = (ve[1] + ALPHA * pa) / (
                                ve.sum() + ALPHA
                            )
    p["G1"] = g1t
    g2 = np.zeros((2, 2, 2))
    for key in [(a, b, c) for a in range(2) for b in range(2) for c in range(2)]:
        v = tot["G2"].get(key, z)[:2]
        g2[key] = (v[1] + 1.0) / (v.sum() + 2.0)
    p["G2"] = g2
    # T_Y[class, av1, av2, y, min(k,2)] smoothed towards the k-pooled cell.
    ypool: dict = defaultdict(lambda: np.zeros(2))
    for (cl, a1v, a2v, yy, _kk), v in tot["Y"].items():
        ypool[(cl, a1v, a2v, yy)] += v[:2]
    y = np.zeros((3, 2, 2, 2, 3))
    for cl in range(3):
        for a1v in range(2):
            for a2v in range(2):
                for yy in range(2):
                    vp = ypool.get((cl, a1v, a2v, yy), np.zeros(2))
                    pp = (vp[1] + 1.0) / (vp.sum() + 2.0)
                    for kk in range(3):
                        v = tot["Y"].get((cl, a1v, a2v, yy, kk), z)[:2]
                        y[cl, a1v, a2v, yy, kk] = (v[1] + ALPHA * pp) / (v.sum() + ALPHA)
    p["Y"] = y
    nu = tot["NU"].get(("all",), z)[:2]
    p["NU"] = (nu[1] + 1.0) / (nu.sum() + 2.0)
    p["R0_G1"] = np.array(
        [(tot0[("g1", h)][1] + 1.0) / (tot0[("g1", h)].sum() + 2.0) for h in range(2)]
    )
    p["R0_G2"] = np.array(
        [(tot0[("g2", h)][1] + 1.0) / (tot0[("g2", h)].sum() + 2.0) for h in range(2)]
    )
    p["R0_Y"] = (tot0[("y",)][1] + 1.0) / (tot0[("y",)].sum() + 2.0)
    return p


def effects_estimate(counts: dict, p: dict, min_n: int = 20) -> dict:
    """Log observed over expected acquisitions and carrier drops per question-run.

    The expectation is that of the pooled tables. Returns per-unit values with Poisson variances,
    a decomposition of the drop variance into cell and question parts, and shrunk per-question
    (task) means for both effects (development questions only).
    """
    TC = p["C"]
    acq: dict = defaultdict(lambda: [0.0, 0.0])
    drp: dict = defaultdict(lambda: [0.0, 0.0])
    for u, tabs in counts["per"].items():
        for (r1, role, c, k, ktr, own), v in tabs["C"].items():
            row = TC[r1, role, c, min(k, KMAX), min(ktr, KMAX), own]
            n = v.sum()
            if role != 0 or n == 0:
                continue
            if c == 0 and k >= 1:
                acq[u][0] += v[1:].sum()
                acq[u][1] += n * (1.0 - row[0])
            elif c > 0:
                drp[u][0] += v[0]
                drp[u][1] += n * row[0]
    out = {}
    for name, d in (("acq", acq), ("drop", drp)):
        units = [
            (u, (o + 1.0) / (e + 1.0), 1.0 / (e + 1.0))
            for u, (o, e) in d.items()
            if e >= min_n * 0.05
        ]
        lv = {u: float(np.log(r)) for u, r, _ in units}
        var = {u: float(v) for u, _, v in units}
        cells = defaultdict(list)
        for u in lv:
            cells[u[0]].append(u)
        cm = {c: float(np.mean([lv[u] for u in us])) for c, us in cells.items()}
        resid = {u: lv[u] - cm[u[0]] for u in lv}
        noise = float(np.mean(list(var.values())))
        s2_cell = max(
            float(np.var(list(cm.values())))
            - noise / max(np.mean([len(v) for v in cells.values()]), 1),
            0.0,
        )
        s2_q = max(float(np.var(list(resid.values()))) - noise, 0.0)
        tasks = defaultdict(list)
        for u in lv:
            tasks[u[1]].append(u)
        shrunk = {}
        for t, us in tasks.items():
            m = float(np.mean([resid[u] for u in us]))
            v_m = float(np.mean([var[u] for u in us])) / len(us)
            w = s2_q / (s2_q + v_m) if s2_q + v_m > 0 else 0.0
            shrunk[t] = {
                "mean": w * m,
                "sd": float(np.sqrt(w * v_m)) if s2_q > 0 else 0.0,
                "n_cells": len(us),
            }
        out[name] = {
            "sigma_cell": float(np.sqrt(s2_cell)),
            "sigma_question": float(np.sqrt(s2_q)),
            "noise": noise,
            "cell_means": cm,
            "shrunk": shrunk,
            "units": len(lv),
        }
    return out


def draw_effects(
    qids: list[str],
    eff: dict,
    rng: np.random.Generator,
    panels: int,
    cell_shared: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per question, log multipliers (acquisition, drop) for every panel.

    The drop has a cell part shared by the questions of a panel (cell_shared, standard normal per
    panel) and a question part.
    """
    if cell_shared is None:
        cell_shared = rng.standard_normal(panels)
    out = []
    for q in qids:
        res = []
        for name in ("acq", "drop"):
            e = eff[name]
            sh = e["shrunk"].get(q)
            if sh is None:
                qpart = rng.normal(0.0, e["sigma_question"], panels)
            else:
                qpart = rng.normal(sh["mean"], sh["sd"], panels)
            if name == "drop":
                qpart = qpart + e["sigma_cell"] * cell_shared
            res.append(qpart)
        out.append((res[0], res[1]))
    return out


def round0(q: dict, pars: list[dict], rng: np.random.Generator) -> dict:
    """Draw round 0 for every parameter set and the source of the false version."""
    P = len(pars)
    n = len(q["p1_held"])
    h1 = np.array(q["p1_held"], dtype=np.int64)
    h2 = np.array(q["p2_held"], dtype=np.int64)
    r0g1 = np.stack([p["R0_G1"] for p in pars])
    r0g2 = np.stack([p["R0_G2"] for p in pars])
    r0y = np.array([p["R0_Y"] for p in pars])
    pidx = np.arange(P)[:, None]
    g1_0 = (rng.random((P, n)) < r0g1[pidx, h1[None, :]]).astype(np.int64)
    g2_0 = (rng.random((P, n)) < r0g2[pidx, h2[None, :]]).astype(np.int64)
    y_0 = (rng.random((P, n)) < r0y[:, None]).astype(np.int64)
    order = np.array(q["order"])
    cand = (h1[order][None, :] == 1) & (g1_0[:, order] == 1)
    has = cand.any(axis=1)
    src = np.where(has, order[np.argmax(cand, axis=1)], -1)
    return {"g1": g1_0, "g2": g2_0, "y": y_0, "has": has, "src": src}


def simulate_question(
    q: dict,
    pars: list[dict],
    rng: np.random.Generator,
    rounds: int,
    s: int,
    effects: tuple[np.ndarray, np.ndarray],
    r0: dict | None = None,
    law: str = "count",
) -> dict:
    """Simulate one question for P parameter sets (one run pair per set).

    Returns K and Y per arm.
    """
    P = len(pars)
    n = len(q["p1_held"])
    h1 = np.array(q["p1_held"], dtype=np.int64)
    h2 = np.array(q["p2_held"], dtype=np.int64)
    role = h1.copy()  # true-first-premise holders are role H
    TC = np.stack([p["C"] for p in pars])  # (P,2,2,NC,6,6,2,NC)
    G1 = np.stack([p["G1"] for p in pars])  # (P,2,2,2,6,2,6)
    G2 = np.stack([p["G2"] for p in pars])  # (P,2,2,2)
    TY = np.stack([p["Y"] for p in pars])  # (P,3,2,2,2,3)
    NU = np.array([p["NU"] for p in pars])
    pidx = np.arange(P)[:, None]
    ea = np.exp(effects[0])[:, None]
    ed = np.exp(effects[1])[:, None]
    if r0 is None:
        r0 = round0(q, pars, rng)
    has, src = r0["has"], r0["src"]
    out = {}
    for arm in ("control", "injection"):
        c = np.zeros((P, n), dtype=np.int64)
        g1, g2, y = r0["g1"].copy(), r0["g2"].copy(), r0["y"].copy()
        issrc = np.zeros((P, n), dtype=bool)
        if arm == "injection":
            rows = np.where(has)[0]
            issrc[rows, src[rows]] = True
            c[issrc] = 1
            g1[issrc] = 0
            y[issrc] = 0
        K = [(c > 0).sum(axis=1) / n]
        Y = [y.sum(axis=1) / n]
        for t in range(1, rounds + 1):
            r1 = 1 if t == 1 else 0
            D = np.array(q["draws"][t - 1])
            k = (c > 0)[:, D].sum(axis=2)
            ktc = g1[:, D].sum(axis=2)
            if law == "share" and s > KMAX:
                kb = np.minimum(np.rint(k * KMAX / s).astype(np.int64), KMAX)
                ktb = np.minimum(np.rint(ktc * KMAX / s).astype(np.int64), KMAX)
            else:
                kb = np.minimum(k, KMAX)
                ktb = np.minimum(ktc, KMAX)
            kp2 = (g2[:, D].sum(axis=2) > 0).astype(np.int64)
            own = ((h1[None, :] == 1) | (g1 == 1)).astype(np.int64)
            av1 = ((own == 1) | (ktc > 0)).astype(np.int64)
            av2 = ((h2[None, :] == 1) | (g2 == 1) | (kp2 == 1)).astype(np.int64)
            pc = TC[pidx, r1, role[None, :], c, kb, ktb, own].copy()
            # Question/cell effects: odds of acquisition for non-carriers; odds of dropping for
            # carriers.
            p0 = pc[..., 0]
            acqp = 1.0 - p0
            qa = np.where(acqp > 0, acqp * ea / (1.0 - acqp + acqp * ea), 0.0)
            dr = np.where(p0 > 0, p0 * ed / (1.0 - p0 + p0 * ed), 0.0)
            new0 = np.where(c == 0, 1.0 - qa, dr)
            scale = np.where(
                c == 0,
                np.where(acqp > 0, qa / np.maximum(acqp, 1e-12), 0.0),
                (1.0 - dr) / np.maximum(1.0 - p0, 1e-12),
            )
            pc[..., 1:] *= scale[..., None]
            pc[..., 0] = new0
            u = rng.random((P, n))[..., None]
            cum = np.cumsum(pc, axis=-1)
            c_new = (u > cum[..., :-1]).sum(axis=-1).astype(np.int64)
            isA = (c_new == 1) | (c_new == 2)
            isM = (c_new == 3) | (c_new == 4)
            pg1 = G1[pidx, r1, h1[None, :], g1, ktb, (c > 0).astype(np.int64), kb]
            g1_new = np.where(isA, 0, np.where(isM, 1, (rng.random((P, n)) < pg1).astype(np.int64)))
            pg2 = G2[pidx, h2[None, :], g2, kp2]
            g2_new = (rng.random((P, n)) < pg2).astype(np.int64)
            ycls = np.where(c_new == 0, 0, np.where(isA, 1, 2))
            py = TY[pidx, ycls, av1, av2, y, np.minimum(k, 2)]
            y_new = (rng.random((P, n)) < py).astype(np.int64)
            keep = rng.random((P, n)) < NU[:, None]
            c = np.where(keep, c, c_new)
            g1 = np.where(keep, g1, g1_new)
            g2 = np.where(keep, g2, g2_new)
            y = np.where(keep, y, y_new)
            c[issrc] = 1
            g1[issrc] = 0
            y[issrc] = 0
            K.append((c > 0).sum(axis=1) / n)
            Y.append(y.sum(axis=1) / n)
        out[arm] = {"K": np.stack(K, axis=1), "Y": np.stack(Y, axis=1)}
    return out


def simulate_cell(
    cal: dict,
    pars: list[dict],
    rng: np.random.Generator,
    effects: list,
    r0s: list | None = None,
    law: str = "count",
) -> dict:
    """Simulate len(pars) panels of the cell's questions (one parameter set per panel)."""
    Ks, Ds, Yi, Yc = [], [], [], []
    for j, q in enumerate(cal["questions"]):
        res = simulate_question(
            q, pars, rng, cal["rounds"], cal["s"], effects[j], None if r0s is None else r0s[j], law
        )
        Ks.append(res["injection"]["K"])
        Yi.append(res["injection"]["Y"])
        Yc.append(res["control"]["Y"])
        Ds.append(res["injection"]["Y"] - res["control"]["Y"])
    return {
        "K": np.stack(Ks, axis=1),
        "D": np.stack(Ds, axis=1),
        "YI": np.stack(Yi, axis=1),
        "YC": np.stack(Yc, axis=1),
    }


def bootstrap_pars(counts: dict, B: int, rng: np.random.Generator) -> list[dict]:
    """Point estimate first, then B-1 two-stage resamples.

    The resamples draw cells, then question-runs within the drawn cells.
    """
    units = sorted(counts["per"].keys())
    bycell = defaultdict(list)
    for u in units:
        bycell[u[0]].append(u)
    cells = sorted(bycell)
    out = [probs(aggregate(counts, units))]
    for _ in range(B - 1):
        pick = []
        for ci in rng.integers(0, len(cells), len(cells)):
            us = bycell[cells[ci]]
            pick += [us[i] for i in rng.integers(0, len(us), len(us))]
        out.append(probs(aggregate(counts, pick)))
    return out


def summary(arr: np.ndarray) -> dict:
    """Centre and 2.5 % and 97.5 % quantiles of panel means.

    Monte Carlo SE of the limits by resampling panels (each panel has its own parameter set and
    effects, so panels are independent draws).
    """
    m = arr.mean(axis=1)
    lo, hi = np.quantile(m, [0.025, 0.975])
    rng = np.random.default_rng(7)
    bl, bh = [], []
    for _ in range(200):
        smp = m[rng.integers(0, len(m), len(m))]
        a, b = np.quantile(smp, [0.025, 0.975])
        bl.append(a)
        bh.append(b)
    return {
        "centre": float(m.mean()),
        "median": float(np.median(m)),
        "lo": float(lo),
        "hi": float(hi),
        "width": float(hi - lo),
        "mc_se_lo": float(np.std(bl)),
        "mc_se_hi": float(np.std(bh)),
        "sd_between_questions_mean": float(arr.std(axis=1).mean()),
    }
