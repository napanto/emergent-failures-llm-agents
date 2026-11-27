"""Revision R6 of the propagation model: R5 with a share-law drop and inherited provenance.

Two changes to R5, both read off the four validation cells opened at
s = 1, 2, 5, 10 (V5, V1, V3, V2):

1. Drop (role O, carrier state c in 1..4), random intercept v per
   question-run::

       logit p = d_c + b1 tau + b2 1[i = 0] + b3 1[k + i = 0] + b4 min(t, 8)/8
                 + delta_d log(5/min(s, 10)) + v,
       tau = i / (k + i)  (0 when no delivered report carries either version),

   k = delivered false copies, i = delivered independent true copies. It
   mirrors the acquisition, which depends on log(k / (k + i)), on 1[i = 0] and
   on delta log(5/s). R4 and R5 used log(1+k), log(1+i), 1[i=0], 1[k=0]: at
   s = 5 a carrier that rereads no false copy reads four or five true copies,
   and the form extrapolated the drop for (k = 0, i = 1) to 0.12-0.15 where
   every cell shows 0.3-0.5.
2. Split of the carrier state given the event (role O): table S indexed by
   (round bin, state before, own, min(i, 3), h), with h = 0 when no false
   copy is delivered (k = 0), 1 when every delivered false copy is declared
   ``read`` by its author, 2 when at least one is declared ``held`` (states A
   held, M held; the source is A held). A new carrier that reads only ``read``
   copies declares ``held`` in 0-3 % of the decisions, one that reads a
   ``held`` copy in 50-92 %: the declaration is inherited from the copy. R5
   indexed the split by round bin and 1[i = 0] only. As in R5 the table is
   estimated on the design class (N, r) and shrunk towards the pooled one (a
   class by execution environment was tried and not adopted).

Acquisition, role H rows of table C, true-premise relay, second premise,
answer, invalid outputs, round 0, question and cell effects: R4 and R5,
unchanged in form, refitted on the development data that now include V1, V2,
V3 and V5.
"""

from __future__ import annotations

import csv
import gzip
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2
import r4
import r5
from r4 import design_acq, expit
from r5 import tbin

# Upper-case names follow the notation of the model (K, Y, D, T_C, G1, ...).
# ruff: noqa: N802, N806

NTB = r5.NTB
NIB = 4
NH = 3
ALPHA = r2.ALPHA
NC = r2.NC
ACQ_NAMES = r4.ACQ_NAMES
DROP_NAMES = [
    "d_A_held",
    "d_A_read",
    "d_M_held",
    "d_M_read",
    "b1_true_share",
    "b2_no_true_copy",
    "b3_no_premise_copy",
    "b4_ramp",
    "delta_d_log5_s",
]
DELTA_D_INDEX = 8
# The designs vary s from 1 to 10; the full-board cells (s = N - 1) enter the dilution term
# as s = 10.
S_CAP = 10.0


def design_drop(
    c: np.ndarray,
    k: np.ndarray,
    i: np.ndarray,
    t: np.ndarray | int,
    s: np.ndarray | int,
) -> np.ndarray:
    """Design matrix of R6's drop model (see the module docstring)."""
    c = np.asarray(c)
    k = np.asarray(k, dtype=float)
    i = np.asarray(i, dtype=float)
    tot = k + i
    tau = np.where(tot > 0, i / np.maximum(tot, 1.0), 0.0)
    one = np.ones_like(k)
    cols = [(c == j).astype(float) for j in range(1, 5)]
    cols += [
        tau,
        (i == 0).astype(float),
        (tot == 0).astype(float),
        np.minimum(np.asarray(t, dtype=float), 8.0) / 8.0 * one,
        np.log(5.0 / np.minimum(np.asarray(s, dtype=float), S_CAP)) * one,
    ]
    return np.stack(cols, axis=-1)


def hclass(k: int, k_held: int) -> int:
    """Class h of the delivered false copies: 0 none, 1 only read, 2 at least one held."""
    return 0 if k == 0 else (2 if k_held >= 1 else 1)


def _keep(row: dict, cells: tuple[str, ...]) -> bool:
    return (
        row["cell_no"] in cells
        and row["arm"] == "injection"
        and row["outcome"] == "valid"
        and row["role"] not in ("source", "holder_true")
    )


def load_rows(sources: list[tuple[Path, tuple[str, ...]]]) -> dict:
    """Acquisition and drop rows per question-run.

    Acquisition rows are (nA, nM, i, own, r1, y, s, event), as in R4; drop rows are
    (c, k, i, t, s, event).
    """
    acq, drp = defaultdict(list), defaultdict(list)
    for events, cells in sources:
        with gzip.open(events, "rt") as fh:
            for row in csv.DictReader(fh):
                if not _keep(row, cells):
                    continue
                unit = (row["cell_no"], row["task"])
                c = r2.cstate(row["pre_carrier"], row["pre_type"], row["pre_cf_src"])
                c2 = r2.cstate(row["post_carrier"], row["post_type"], row["post_cf_src"])
                nA, nM, k, i = r4.exposure(row)
                own = int(row["p1_av_held"] == "1" or row["p1_av_prev"] == "1")
                t = int(row["t"])
                if c == 0 and k >= 1:
                    acq[unit].append(
                        (
                            nA,
                            nM,
                            i,
                            own,
                            int(t == 1),
                            int(row["pre_correct"]),
                            r4.s_of(row),
                            int(c2 > 0),
                        )
                    )
                elif c > 0:
                    drp[unit].append((c, k, i, t, r4.s_of(row), int(c2 == 0)))
    return {
        "acq": {u: np.array(v) for u, v in acq.items()},
        "drop": {u: np.array(v) for u, v in drp.items()},
    }


def X_of(name: str, a: np.ndarray) -> np.ndarray:
    """Design matrix of the rows of one model."""
    if name == "acq":
        return design_acq(a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5], a[:, 6], True)
    return design_drop(a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4])


class Stacked(r4.Stacked):
    """r4.Stacked with R6's design matrices.

    The likelihood and the empirical-Bayes means are R4's.
    """

    def __init__(self, rows: dict, name: str) -> None:
        units = sorted(rows[name])
        Xs, ys, starts, n = [], [], [], 0
        for u in units:
            a = rows[name][u]
            Xs.append(X_of(name, a))
            ys.append(a[:, -1].astype(float))
            starts.append(n)
            n += len(a)
        self.units = units
        self.X = np.concatenate(Xs)
        self.y = np.concatenate(ys)
        self.starts = np.array(starts)
        self.gid = np.repeat(np.arange(len(units)), np.diff(np.append(self.starts, n)))


def fit(rows: dict) -> tuple[dict, dict, dict]:
    """Fit the acquisition and drop models; return fits, covariances and stacked rows."""
    g, covs, sts = {}, {}, {}
    for name in ("acq", "drop"):
        st = Stacked(rows, name)
        g[name] = r4.fit_one(st, name)
        covs[name] = r4.numeric_cov(st, g[name])
        sts[name] = st
    return g, covs, sts


def split_key(row: dict) -> tuple | None:
    """Key and outcome of a row in table S.

    The key is (N, r, round bin, state before, own, min(i,3), h) and the outcome the state after;
    None when the row is not in table S.
    """
    c2 = r2.cstate(row["post_carrier"], row["post_type"], row["post_cf_src"])
    if c2 == 0:
        return None
    c = r2.cstate(row["pre_carrier"], row["pre_type"], row["pre_cf_src"])
    _, _, k, i = r4.exposure(row)
    if c == 0 and k < 1:
        return None
    own = int(row["p1_av_held"] == "1" or row["p1_av_prev"] == "1")
    h = hclass(k, int(row["k_cf_A_held"]) + int(row["k_cf_M_held"]))
    return (
        int(row["N"]),
        int(row["r"]),
        tbin(int(row["t"])),
        c,
        own,
        min(max(i, 0), NIB - 1),
        h,
    ), c2


def split_counts(sources: list[tuple[Path, tuple[str, ...]]]) -> dict:
    """Counts of table S per question-run."""
    per: dict = defaultdict(lambda: defaultdict(lambda: np.zeros(NC)))
    for events, cells in sources:
        with gzip.open(events, "rt") as fh:
            for row in csv.DictReader(fh):
                if not _keep(row, cells):
                    continue
                kc = split_key(row)
                if kc is None:
                    continue
                per[(row["cell_no"], row["task"])][kc[0]][kc[1]] += 1
    return per


def load_counts(sources: list[tuple[Path, Path, tuple[str, ...]]]) -> dict:
    """R4's tables plus the counts of table S, per question-run."""
    per: dict = {}
    r0: dict = {}
    for events, round0, cells in sources:
        part = r4.load_counts(cells, events, round0)
        assert not set(part["per"]) & set(per)
        per.update(part["per"])
        r0.update(part["r0"])
    sp = split_counts([(e, c) for e, _, c in sources])
    for u, tab in sp.items():
        per[u]["S"] = tab
    return {"per": per, "r0": r0}


def _table(
    exact: dict, mid: dict, parent: Callable[[int, int, int, int, int], np.ndarray]
) -> np.ndarray:
    """Smooth one table S.

    Exact cell (round bin, state, own, i, h) towards (round bin, state, own, h), that towards
    ``parent``.
    """
    S = np.zeros((NTB, NC, 2, NIB, NH, 4))
    z = np.zeros(4)
    for c in range(NC):
        for tb in range(NTB):
            for own in range(2):
                for h in range(NH):
                    vm = mid.get((tb, c, own, h), z)
                    for ib in range(NIB):
                        pm = (vm + ALPHA * parent(tb, c, own, ib, h)) / (vm.sum() + ALPHA)
                        ve = exact.get((tb, c, own, ib, h), z)
                        S[tb, c, own, ib, h] = (ve + ALPHA * pm) / (ve.sum() + ALPHA)
    return S


def split_table(tot: dict) -> dict:
    """Split tables: {"pooled": S, (N, r): S, ...}.

    S[round bin, state before, own, min(i,3), h, state after - 1]. Pooled: exact
    cell -> (round bin, state, own, h) -> (state, own, h) -> (state, h); design class: exact ->
    (round bin, state, own, h) -> the pooled table. Weight ALPHA at every level, as R2's tables.
    """
    exact: dict = defaultdict(lambda: np.zeros(4))
    mid: dict = defaultdict(lambda: np.zeros(4))
    top: dict = defaultdict(lambda: np.zeros(4))
    base: dict = defaultdict(lambda: np.zeros(4))
    cls: dict = defaultdict(
        lambda: (defaultdict(lambda: np.zeros(4)), defaultdict(lambda: np.zeros(4)))
    )
    for (N, r, tb, c, own, ib, h), v in tot.items():
        exact[(tb, c, own, ib, h)] += v[1:]
        mid[(tb, c, own, h)] += v[1:]
        top[(c, own, h)] += v[1:]
        base[(c, h)] += v[1:]
        cls[(N, r)][0][(tb, c, own, ib, h)] += v[1:]
        cls[(N, r)][1][(tb, c, own, h)] += v[1:]
    z = np.zeros(4)

    def parent(tb: int, c: int, own: int, ib: int, h: int) -> np.ndarray:
        b = base.get((c, h), z)
        pb = (b + 0.25) / (b.sum() + 1.0)
        t = top.get((c, own, h), z)
        return (t + ALPHA * pb) / (t.sum() + ALPHA)

    pooled = _table(exact, mid, parent)
    out = {"pooled": pooled}
    for key, (ex, mi) in cls.items():
        out[key] = _table(ex, mi, lambda tb, c, own, ib, h: pooled[tb, c, own, ib, h])
    return out


def probs(agg: dict) -> dict:
    """R2's tables plus R6's split table S."""
    p = r2.probs(agg)
    p["S"] = split_table(agg["tot"].get("S", {}))
    return p


def simulate_question(
    q: dict,
    pars: list[dict],
    glmm: list[dict],
    rng: np.random.Generator,
    rounds: int,
    effects: tuple[np.ndarray, np.ndarray],
    r0: dict | None = None,
    detail: bool = False,
    design: tuple[int, int] | None = None,
) -> dict:
    """Simulate one question as r5.simulate_question, with R6's drop and table S.

    The declared provenance is inherited through h.
    """
    P = len(pars)
    n = len(q["p1_held"])
    h1 = np.array(q["p1_held"], dtype=np.int64)
    h2 = np.array(q["p2_held"], dtype=np.int64)
    role = h1.copy()
    TC = np.stack([p["C"] for p in pars])
    TS = np.stack([p["S"].get(design, p["S"]["pooled"]) for p in pars])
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
        AH = [(c == 1).sum(axis=1) / n]
        for t in range(1, rounds + 1):
            r1 = 1 if t == 1 else 0
            tb = tbin(t)
            D = np.array(q["draws"][t - 1])
            s = D.shape[1]
            isA = (c == 1) | (c == 2)
            isMc = c >= 3
            nA = isA[:, D].sum(axis=2)
            nM = isMc[:, D].sum(axis=2)
            kH = ((c == 1) | (c == 3))[:, D].sum(axis=2)
            k = nA + nM
            ktc = g1[:, D].sum(axis=2)
            ind = np.maximum(ktc - nM, 0)  # M carriers have g1 = 1
            kb, ktb, ib = np.minimum(k, 5), np.minimum(ktc, 5), np.minimum(ind, 5)
            kp2 = (g2[:, D].sum(axis=2) > 0).astype(np.int64)
            own = ((h1[None, :] == 1) | (g1 == 1)).astype(np.int64)
            av1 = ((own == 1) | (ktc > 0)).astype(np.int64)
            av2 = ((h2[None, :] == 1) | (g2 == 1) | (kp2 == 1)).astype(np.int64)
            pc = TC[pidx, r1, role[None, :], c, kb, ib, own].copy()
            Xa = design_acq(nA, nM, ind, own, r1, y, s)
            pa = np.where(k >= 1, expit((Xa * BA[:, None, :]).sum(-1) + ua), 0.0)
            Xd = design_drop(np.maximum(c, 1), k, ind, t, s)
            pd = expit((Xd * BD[:, None, :]).sum(-1) + vd)
            hh = np.where(k == 0, 0, np.where(kH >= 1, 2, 1))
            split = TS[pidx, tb, c, own, np.minimum(ind, NIB - 1), hh]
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
            AH.append((c == 1).sum(axis=1) / n)
        out[arm] = {"K": np.stack(K, axis=1), "Y": np.stack(Y, axis=1)}
        if detail and arm == "injection":
            out[arm]["AH"] = np.stack(AH, axis=1)
    return out
