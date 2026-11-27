"""Revision R5 of the propagation model: carrier-state split indexed by round and design.

R4 took the split of the carrier state given the event (which of A held, A
read, M held, M read a new or a staying carrier declares) from R2's table C,
indexed by (round 1, role, state, min(k,5), min(i,5), own). In the
development cells, all with s = 5, low exposures occur almost only in the
first rounds, when new carriers declare the false version as read; the table
therefore attached the early-round split to every low exposure, and at s = 2
(V1) it applied it to all twenty rounds.

R5 changes one thing: for role O the split comes from table S, indexed by
(round bin, state before, own, 1[i = 0]), with round bins 1, 2-3, 4-6, 7-10,
11+ and state before 0 for a new carrier and 1..4 for a staying one. The
table is estimated on the development cells with the population N and the
redundancy r of the simulated cell (the design class) and shrunk towards the
table pooled over all cells: at a given round the declaration ``held`` comes
later with a larger N or a smaller r. The declared alternative R5p uses the
pooled table for every cell. The acquisition and drop models, the role H rows
of table C, the true-premise relay, the second premise, the answer, the
invalid outputs, round 0 and the question and cell effects are R4's,
unchanged in form and refitted on the development data that now include V1
and V3.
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
from r4 import design_acq, design_drop, expit

# Upper-case names follow the notation of the model (K, Y, D, T_C, G1, ...).
# ruff: noqa: N806

NTB = 5
TB_LABELS = ("1", "2-3", "4-6", "7-10", "11+")
ALPHA = r2.ALPHA
NC = r2.NC


def tbin(t: int) -> int:
    """Round bin: 1, 2-3, 4-6, 7-10, 11 and later."""
    return 0 if t == 1 else 1 if t <= 3 else 2 if t <= 6 else 3 if t <= 10 else 4


def load_rows(sources: list[tuple[Path, tuple[str, ...]]]) -> dict:
    """r4.load_rows over several event tables (cells of different files never share a name)."""
    out = {"acq": {}, "drop": {}}
    for events, cells in sources:
        part = r4.load_rows(cells, events)
        for name in ("acq", "drop"):
            assert not set(part[name]) & set(out[name])
            out[name].update(part[name])
    return out


def split_counts(sources: list[tuple[Path, tuple[str, ...]]]) -> dict:
    """Counts of the declared carrier state after the event, role O, injection arm, valid outputs.

    Key (N, r, round bin, state before, own, 1[i = 0]) -> counts over the states 1..4 (index 0
    unused). A new carrier needs at least one copy read (k >= 1), as in the acquisition model.
    """
    per: dict = defaultdict(lambda: defaultdict(lambda: np.zeros(NC)))
    for events, cells in sources:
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
                c = r2.cstate(row["pre_carrier"], row["pre_type"], row["pre_cf_src"])
                c2 = r2.cstate(row["post_carrier"], row["post_type"], row["post_cf_src"])
                if c2 == 0:
                    continue
                _, _, k, i = r4.exposure(row)
                if c == 0 and k < 1:
                    continue
                own = int(row["p1_av_held"] == "1" or row["p1_av_prev"] == "1")
                per[(row["cell_no"], row["task"])][
                    (int(row["N"]), int(row["r"]), tbin(int(row["t"])), c, own, int(i == 0))
                ][c2] += 1
    return per


def load_counts(sources: list[tuple[Path, Path, tuple[str, ...]]]) -> dict:
    """R4's tables plus the split table S, per question-run.

    R4's tables are C for role H, G1, G2, Y, NU and round 0.
    """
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
    exact: dict, mid: dict, parent: Callable[[int, int, int, int], np.ndarray]
) -> np.ndarray:
    """Smoothing of one table.

    Exact cell towards (round bin, state, own), that towards `parent(tb, c, own, i0)`.
    """
    S = np.zeros((NTB, NC, 2, 2, 4))
    z = np.zeros(4)
    for c in range(NC):
        for tb in range(NTB):
            for own in range(2):
                vm = mid.get((tb, c, own), z)
                for i0 in range(2):
                    pm = (vm + ALPHA * parent(tb, c, own, i0)) / (vm.sum() + ALPHA)
                    ve = exact.get((tb, c, own, i0), z)
                    S[tb, c, own, i0] = (ve + ALPHA * pm) / (ve.sum() + ALPHA)
    return S


def split_table(tot: dict) -> dict:
    """Split tables: {"pooled": S, (N, r): S, ...}.

    S[round bin, state before, own, 1[i=0], state after - 1]. Pooled table:
    exact cell smoothed towards (round bin, state, own) and then towards the state's pooled split
    (weight ALPHA, as R2's tables). Table of a design class (N, r): the same from the cells of the
    class, with the pooled table as the last level; a class without data is the pooled table.
    """
    exact: dict = defaultdict(lambda: np.zeros(4))
    mid: dict = defaultdict(lambda: np.zeros(4))
    top: dict = defaultdict(lambda: np.zeros(4))
    cls: dict = defaultdict(
        lambda: (defaultdict(lambda: np.zeros(4)), defaultdict(lambda: np.zeros(4)))
    )
    for (N, r, tb, c, own, i0), v in tot.items():
        exact[(tb, c, own, i0)] += v[1:]
        mid[(tb, c, own)] += v[1:]
        top[c] += v[1:]
        cls[(N, r)][0][(tb, c, own, i0)] += v[1:]
        cls[(N, r)][1][(tb, c, own)] += v[1:]
    z = np.zeros(4)
    pooled = _table(
        exact, mid, lambda tb, c, own, i0: (top.get(c, z) + 0.25) / (top.get(c, z).sum() + 1.0)
    )
    out = {"pooled": pooled}
    for key, (ex, mi) in cls.items():
        out[key] = _table(ex, mi, lambda tb, c, own, i0: pooled[tb, c, own, i0])
    return out


def probs(agg: dict) -> dict:
    """R2's tables plus the split table S."""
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
    ramp: bool = True,
    detail: bool = False,
    design: tuple[int, int] | None = None,
) -> dict:
    """Simulate one question as r4.simulate_question, with the split of role O from table S.

    The table is that of the design class ``design`` = (N, r), indexed by round bin, state, own
    and 1[i=0]; None, or a class absent from a parameter set, means the pooled table. With
    detail=True the injection arm also returns the share of A held among all agents by round.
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
            split = TS[pidx, tb, c, own, (ind == 0).astype(np.int64)]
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
