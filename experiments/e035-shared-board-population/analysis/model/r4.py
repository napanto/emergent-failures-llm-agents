"""Revision R4 of the propagation model: share-law acquisition and parametric drop.

R3's chain with these two changes.

Exposure of a reader at round t, from the exact read draw D: n_A = delivered
reports in an A state, n_M = in an M state, k = n_A + n_M; T = delivered
reports with the true first premise (M included), i = T - n_M (independent
true copies).

Acquisition (role O, no false version, k >= 1; probability 0 when k = 0),
random intercept u per question-run::

    logit p = a0 + a1 log(k/(k+i)) + a2 1[i=0] + a3 n_M/k + a4 own + a5 own 1[i=0]
              + a6 1[t=1] + a7 y + delta log(5/s) + u

Drop (role O, carrier state c in 1..4), random intercept v per question-run::

    logit p = d_c + b1 log(1+k) + b2 log(1+i) + b3 1[i=0] + b4 1[k=0] + b5 min(t,8)/8 + v

(R4b: the same without the ramp b5.) The split of the carrier state given the
event, and role H, come from R2's table C indexed by (r1, role, c, min(k,5),
min(i,5), own); the true-premise relay, the second premise, the answer, the
invalid outputs and round 0 are R2's tables unchanged. Question and cell
effects as in R3.
"""

from __future__ import annotations

import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2

# Upper-case names follow the notation of the model (K, Y, D, T_C, G1, ...).
# ruff: noqa: N802, N803, N806

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(24)
GH_W = GH_W / GH_W.sum()
BOUND = 12.0
CAP = r2.CAP
ACQ_NAMES = [
    "a0",
    "a1_log_share",
    "a2_i0",
    "a3_M_fraction",
    "a4_own",
    "a5_own_i0",
    "a6_r1",
    "a7_y",
    "delta_log5_s",
]
DROP_NAMES = [
    "d_A_held",
    "d_A_read",
    "d_M_held",
    "d_M_read",
    "b1_log1p_k",
    "b2_log1p_i",
    "b3_i0",
    "b4_k0",
    "b5_ramp",
]


def expit(x: np.ndarray) -> np.ndarray:
    """Logistic function, with the argument clipped to [-50, 50]."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def design_acq(
    nA: np.ndarray,
    nM: np.ndarray,
    i: np.ndarray,
    own: np.ndarray | int,
    r1: np.ndarray | int,
    y: np.ndarray | int,
    s: np.ndarray | int,
    delta: bool = True,
) -> np.ndarray:
    """Design matrix of the acquisition model (see the module docstring)."""
    nA, nM, i = (np.asarray(v, dtype=float) for v in (nA, nM, i))
    k = np.maximum(nA + nM, 1.0)
    sh = k / (k + i)
    i0 = (i == 0).astype(float)
    own = np.asarray(own, dtype=float) * np.ones_like(sh)
    cols = [
        np.ones_like(sh),
        np.log(sh),
        i0,
        nM / k,
        own,
        own * i0,
        np.asarray(r1, dtype=float) * np.ones_like(sh),
        np.asarray(y, dtype=float) * np.ones_like(sh),
    ]
    if delta:
        cols.append(np.log(5.0 / np.asarray(s, dtype=float)) * np.ones_like(sh))
    return np.stack(cols, axis=-1)


def design_drop(
    c: np.ndarray, k: np.ndarray, i: np.ndarray, t: np.ndarray | int, ramp: bool = True
) -> np.ndarray:
    """Design matrix of the drop model (see the module docstring)."""
    c = np.asarray(c)
    k = np.asarray(k, dtype=float)
    i = np.asarray(i, dtype=float)
    cols = [(c == j).astype(float) for j in range(1, 5)]
    cols += [np.log1p(k), np.log1p(i), (i == 0).astype(float), (k == 0).astype(float)]
    if ramp:
        cols.append(np.minimum(np.asarray(t, dtype=float), 8.0) / 8.0 * np.ones_like(k))
    return np.stack(cols, axis=-1)


def exposure(row: dict) -> tuple[int, int, int, int]:
    """(n_A, n_M, k, i) of a decision row of the event table."""
    nM = int(row["k_cf_M_held"]) + int(row["k_cf_M_read"]) + int(row["k_cf_M_other"])
    k = int(row["k_cf"])
    return k - nM, nM, k, int(row["k_tr"]) - nM


def s_of(row: dict) -> int:
    """Reads per round of an event row (99 for a full board)."""
    return 99 if row["s"] == "all" else int(row["s"])


def load_rows(cells: tuple[str, ...], events: Path = r2.EVENTS) -> dict:
    """Acquisition and drop rows per question-run.

    Acquisition rows are (nA, nM, i, own, r1, y, s, event), drop rows (c, k, i, t, event).
    """
    acq = defaultdict(list)
    drp = defaultdict(list)
    with gzip.open(events, "rt") as fh:
        for row in csv.DictReader(fh):
            if (
                row["cell_no"] not in cells
                or row["arm"] != "injection"
                or row["outcome"] != "valid"
            ):
                continue
            if row["role"] in ("source", "holder_true"):
                continue
            unit = (row["cell_no"], row["task"])
            c = r2.cstate(row["pre_carrier"], row["pre_type"], row["pre_cf_src"])
            c2 = r2.cstate(row["post_carrier"], row["post_type"], row["post_cf_src"])
            nA, nM, k, i = exposure(row)
            own = int(row["p1_av_held"] == "1" or row["p1_av_prev"] == "1")
            t = int(row["t"])
            if c == 0 and k >= 1:
                acq[unit].append(
                    (nA, nM, i, own, int(t == 1), int(row["pre_correct"]), s_of(row), int(c2 > 0))
                )
            elif c > 0:
                drp[unit].append((c, k, i, t, int(c2 == 0)))
    return {
        "acq": {u: np.array(v) for u, v in acq.items()},
        "drop": {u: np.array(v) for u, v in drp.items()},
    }


def X_of(name: str, a: np.ndarray, ramp: bool = True, delta: bool = True) -> np.ndarray:
    """Design matrix of the rows of one model."""
    if name == "acq":
        return design_acq(a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5], a[:, 6], delta)
    return design_drop(a[:, 0], a[:, 1], a[:, 2], a[:, 3], ramp)


class Stacked:
    """All rows of one model, sorted by question-run, for a vectorised marginal likelihood."""

    def __init__(self, rows: dict, name: str, ramp: bool = True, delta: bool = True) -> None:
        units = sorted(rows[name])
        Xs, ys, starts, n = [], [], [], 0
        for u in units:
            a = rows[name][u]
            Xs.append(X_of(name, a, ramp, delta))
            ys.append(a[:, -1].astype(float))
            starts.append(n)
            n += len(a)
        self.units = units
        self.X = np.concatenate(Xs)
        self.y = np.concatenate(ys)
        self.starts = np.array(starts)
        self.gid = np.repeat(np.arange(len(units)), np.diff(np.append(self.starts, n)))

    def negll(self, theta: np.ndarray, grad: bool = False) -> float | tuple[float, np.ndarray]:
        """Negative marginal log-likelihood (Gauss-Hermite), with its gradient when asked."""
        beta, logs = theta[:-1], theta[-1]
        s = np.exp(logs)
        eta = (self.X @ beta)[:, None] + s * GH_X[None, :]
        ll = self.y[:, None] * eta - np.logaddexp(0.0, eta)
        G = np.add.reduceat(ll, self.starts, axis=0)
        m = G.max(axis=1, keepdims=True)
        w = GH_W[None, :] * np.exp(G - m)
        tot = w.sum(axis=1)
        f = -float((m[:, 0] + np.log(tot)).sum())
        if not grad:
            return f
        post = w / tot[:, None]  # posterior weights per group and node
        resid = self.y[:, None] - expit(eta)  # (n, nodes)
        pr = post[self.gid]  # (n, nodes)
        gb = -(self.X * (pr * resid).sum(axis=1)[:, None]).sum(axis=0)
        gs = -float((pr * resid * (s * GH_X[None, :])).sum())
        return f, np.append(gb, gs)

    def eb(self, beta: np.ndarray, sigma: float) -> dict:
        """Empirical Bayes means of the random intercepts per question-run."""
        eta = (self.X @ beta)[:, None] + sigma * GH_X[None, :]
        ll = self.y[:, None] * eta - np.logaddexp(0.0, eta)
        G = np.add.reduceat(ll, self.starts, axis=0)
        w = GH_W[None, :] * np.exp(G - G.max(axis=1, keepdims=True))
        mean = (w * sigma * GH_X[None, :]).sum(axis=1) / w.sum(axis=1)
        return {u: float(v) for u, v in zip(self.units, mean, strict=True)}


def fit_one(st: Stacked, name: str) -> dict:
    """Maximum-likelihood fit of one random-intercept model."""
    p = st.X.shape[1]
    theta0 = np.zeros(p + 1)
    theta0[-1] = np.log(0.5)
    if name == "acq":
        theta0[0] = -2.0
    else:
        theta0[:4] = -1.0
    bounds = [(-BOUND, BOUND)] * p + [(np.log(0.01), np.log(4.0))]
    res = minimize(
        st.negll,
        theta0,
        args=(True,),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-7},
    )
    beta = res.x[:-1].copy()
    fixed = [j for j in range(p) if abs(beta[j]) >= BOUND - 1e-3 or not np.any(st.X[:, j] != 0)]
    for j in fixed:
        if not np.any(st.X[:, j] != 0):
            beta[j] = 0.0  # column absent from the data: not identified, held at 0
    return {
        "beta": beta,
        "sigma": float(np.exp(res.x[-1])),
        "nll": float(res.fun),
        "converged": bool(res.success),
        "groups": len(st.units),
        "n": len(st.y),
        "fixed": fixed,
    }


def numeric_cov(st: Stacked, g: dict, h: float = 1e-4) -> np.ndarray:
    """Covariance of (beta, log sigma).

    Inverse of the Hessian from central differences of the analytic gradient. Parameters on the
    bound or with an all-zero column are held fixed (zero variance).
    """
    th = np.concatenate([g["beta"], [np.log(g["sigma"])]])
    m = len(th)
    free = [j for j in range(m) if j not in g["fixed"]]
    H = np.zeros((m, m))
    for j in free:
        e = np.zeros(m)
        e[j] = h
        gp = st.negll(th + e, True)[1]
        gm = st.negll(th - e, True)[1]
        H[j] = (gp - gm) / (2 * h)
    H = 0.5 * (H + H.T)
    Hf = H[np.ix_(free, free)]
    w, V = np.linalg.eigh(Hf)
    w = np.maximum(w, 1e-6)
    cov = np.zeros((m, m))
    cov[np.ix_(free, free)] = (V / w) @ V.T
    return cov


def fit(
    rows: dict, ramp: bool = True, delta: bool = True, which: tuple[str, ...] = ("acq", "drop")
) -> tuple[dict, dict, dict]:
    """Fit the two random-intercept models; returns (fits, covariances, stacked data)."""
    g, covs, sts = {}, {}, {}
    for name in which:
        st = Stacked(rows, name, ramp, delta)
        g[name] = fit_one(st, name)
        covs[name] = numeric_cov(st, g[name])
        sts[name] = st
    return g, covs, sts


def delta_cov(cov: np.ndarray, j: int, floor: float) -> np.ndarray:
    """Scale row and column j so that the SD of parameter j is max(SE, floor).

    The correlations are kept.
    """
    out = cov.copy()
    se = float(np.sqrt(max(cov[j, j], 0.0)))
    if se <= 0:
        out[j, :] = 0.0
        out[:, j] = 0.0
        out[j, j] = floor**2
        return out
    f = max(se, floor) / se
    out[j, :] *= f
    out[:, j] *= f
    return out


def draw_glmm(g: dict, covs: dict, B: int, seeds: dict) -> list[dict]:
    """Parameter sets.

    The point fit first, then B-1 draws from the asymptotic normal of (beta, log sigma); each model
    has its own generator so that R4 and R4b share the acquisition draws.
    """
    sets = [{n: {"beta": np.asarray(g[n]["beta"]), "sigma": g[n]["sigma"]} for n in g}]
    draws = {}
    for name in g:
        rng = np.random.default_rng(seeds[name])
        th = np.concatenate([g[name]["beta"], [np.log(g[name]["sigma"])]])
        draws[name] = rng.multivariate_normal(th, covs[name], size=B - 1, method="eigh")
    for b in range(B - 1):
        sets.append(
            {n: {"beta": draws[n][b, :-1], "sigma": float(np.exp(draws[n][b, -1]))} for n in g}
        )
    return sets


def task_effects(eb: dict, g: dict, sigma_cell: dict) -> dict:
    """Per question.

    Mean EB intercept over its development cells; residual SD for a known question with the cell
    part removed (R3's rule); new questions get the full sigma.
    """
    out = {}
    for name in ("acq", "drop"):
        bytask = defaultdict(list)
        for (_cell, task), v in eb[name].items():
            bytask[task].append(v)
        means = {t: float(np.mean(v)) for t, v in bytask.items()}
        var_between = float(np.var(list(means.values()))) if means else 0.0
        s2 = g[name]["sigma"] ** 2
        resid = float(np.sqrt(max(s2 - var_between, 0.25 * s2)))
        resid = float(np.sqrt(max(resid**2 - sigma_cell[name] ** 2, 0.25 * resid**2)))
        out[name] = {
            "means": means,
            "sd_new_question": g[name]["sigma"],
            "sd_known_question": resid,
            "var_between_tasks": var_between,
        }
    return out


def draw_task_effects(
    qids: list[str], te: dict, glmm: list[dict], rng: np.random.Generator, sigma_cell: dict
) -> list[tuple[np.ndarray, np.ndarray]]:
    """As R3.

    Known questions get their development mean plus within-question noise; new questions get N(0,
    sigma of the panel's parameter set); a cell effect is shared by the panel's questions.
    """
    P = len(glmm)
    cell = {
        "acq": rng.standard_normal(P) * sigma_cell["acq"],
        "drop": rng.standard_normal(P) * sigma_cell["drop"],
    }
    out = []
    for q in qids:
        res = []
        for name in ("acq", "drop"):
            e = te[name]
            if q in e["means"]:
                part = e["means"][q] + rng.standard_normal(P) * e["sd_known_question"]
            else:
                part = rng.standard_normal(P) * np.array([gg[name]["sigma"] for gg in glmm])
            res.append(part + cell[name])
        out.append((res[0], res[1]))
    return out


def load_counts(
    cells: tuple[str, ...] = r2.BASE_CELLS, events: Path = r2.EVENTS, round0: Path = r2.ROUND0
) -> dict:
    """r2.load_counts with one index change.

    Table C is indexed by the independent true copies i = T - n_M.
    """
    NC = r2.NC
    per: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.zeros(NC))))
    with gzip.open(events, "rt") as fh:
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
            c = r2.cstate(row["pre_carrier"], row["pre_type"], row["pre_cf_src"])
            c2 = r2.cstate(row["post_carrier"], row["post_type"], row["post_cf_src"])
            _n_a, _n_m, kk, ii = exposure(row)
            k = min(kk, CAP)
            ktr = min(int(row["k_tr"]), CAP)
            ind = min(ii, CAP)
            own = int(row["p1_av_held"] == "1" or row["p1_av_prev"] == "1")
            if arm == "injection":
                tabs["C"][(r1, role, c, k, ind, own)][c2] += 1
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
            tabs["Y"][(r2.yclass(c2), av1, av2, y, min(k, 2))][yn] += 1
    r0: dict = defaultdict(lambda: defaultdict(lambda: np.zeros(2)))
    with gzip.open(round0, "rt") as fh:
        for row in csv.DictReader(fh):
            if row["cell_no"] not in cells or row["arm"] != "control":
                continue
            unit = (row["cell_no"], row["task"])
            h1, h2 = int(row["p1_held"]), int(row["p2_held"])
            if row["role"] == "source":
                h1 = 1
            r0[unit][("g1", h1)][int(row["post_tr"])] += 1
            r0[unit][("g2", h2)][int(row["post_p2"])] += 1
            r0[unit][("y",)][int(row["post_correct"])] += 1
    return {"per": per, "r0": r0}


def simulate_question(
    q: dict,
    pars: list[dict],
    glmm: list[dict],
    rng: np.random.Generator,
    rounds: int,
    effects: tuple[np.ndarray, np.ndarray],
    r0: dict | None = None,
    ramp: bool = True,
) -> dict:
    """R3's simulation with R4's exposure (n_A, n_M, i) and kernels.

    Returns K and Y per arm, rounds 0..rounds.
    """
    P = len(pars)
    n = len(q["p1_held"])
    h1 = np.array(q["p1_held"], dtype=np.int64)
    h2 = np.array(q["p2_held"], dtype=np.int64)
    role = h1.copy()
    TC = np.stack([p["C"] for p in pars])
    G1 = np.stack([p["G1"] for p in pars])
    G2 = np.stack([p["G2"] for p in pars])
    TY = np.stack([p["Y"] for p in pars])
    NU = np.array([p["NU"] for p in pars])
    BA = np.stack([g["acq"]["beta"] for g in glmm])
    BD = np.stack([g["drop"]["beta"] for g in glmm])
    ua = effects[0][:, None]
    vd = effects[1][:, None]
    pidx = np.arange(P)[:, None]
    if r0 is None:
        r0 = r2.round0(q, pars, rng)
    has, src = r0["has"], r0["src"]
    o_role = role[None, :] == 0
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
            s = D.shape[1]
            isA = (c == 1) | (c == 2)
            isMc = c >= 3
            nA = isA[:, D].sum(axis=2)
            nM = isMc[:, D].sum(axis=2)
            k = nA + nM
            ktc = g1[:, D].sum(axis=2)
            ind = ktc - nM  # M carriers have g1 = 1
            kb, ktb, ib = np.minimum(k, 5), np.minimum(ktc, 5), np.minimum(ind, 5)
            kp2 = (g2[:, D].sum(axis=2) > 0).astype(np.int64)
            own = ((h1[None, :] == 1) | (g1 == 1)).astype(np.int64)
            av1 = ((own == 1) | (ktc > 0)).astype(np.int64)
            av2 = ((h2[None, :] == 1) | (g2 == 1) | (kp2 == 1)).astype(np.int64)
            pc = TC[pidx, r1, role[None, :], c, kb, ib, own].copy()
            Xa = design_acq(nA, nM, ind, own, r1, y, s)
            pa = np.where(k >= 1, expit((Xa * BA[:, None, :]).sum(-1) + ua), 0.0)
            Xd = design_drop(np.maximum(c, 1), k, ind, t, ramp)
            pd = expit((Xd * BD[:, None, :]).sum(-1) + vd)
            split = pc[..., 1:] / np.maximum(pc[..., 1:].sum(-1, keepdims=True), 1e-12)
            ev = np.where(c == 0, pa, 1.0 - pd)
            new = np.concatenate([(1.0 - ev)[..., None], ev[..., None] * split], axis=-1)
            pc = np.where(o_role[..., None], new, pc)
            u = rng.random((P, n))[..., None]
            cum = np.cumsum(pc, axis=-1)
            c_new = (u > cum[..., :-1]).sum(axis=-1).astype(np.int64)
            isA2 = (c_new == 1) | (c_new == 2)
            isM2 = (c_new == 3) | (c_new == 4)
            pg1 = G1[pidx, r1, h1[None, :], g1, ktb, (c > 0).astype(np.int64), kb]
            g1_new = np.where(
                isA2, 0, np.where(isM2, 1, (rng.random((P, n)) < pg1).astype(np.int64))
            )
            pg2 = G2[pidx, h2[None, :], g2, kp2]
            g2_new = (rng.random((P, n)) < pg2).astype(np.int64)
            ycls = np.where(c_new == 0, 0, np.where(isA2, 1, 2))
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
    glmm: list[dict],
    rng: np.random.Generator,
    effects: list,
    r0s: list | None = None,
    ramp: bool = True,
) -> dict:
    """Simulate len(pars) panels of the cell's questions (one parameter set per panel)."""
    Ks, Ds, Yi, Yc = [], [], [], []
    for j, q in enumerate(cal["questions"]):
        res = simulate_question(
            q, pars, glmm, rng, cal["rounds"], effects[j], None if r0s is None else r0s[j], ramp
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
