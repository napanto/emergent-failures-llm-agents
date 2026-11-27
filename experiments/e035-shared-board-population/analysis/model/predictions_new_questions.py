"""R6's predictions for the candidate designs of the new-question condition V6.

Candidates, all on 30 new questions (selection seed 20261119), the open-weight
model, N = 30, r = 4, three facts per agent, held_fact, random reads, no rule,
20 rounds, run seed 20261119: single conditions with s = 1, 2, 4, 10 reports
read per round (calendars ``V6-s{s}``), and paired contrasts (s_a, s_b) =
(1, 4), (2, 10), (1, 2), (4, 10) with target K20(s_a) - K20(s_b) (and D20), both
arms on the same questions with the same seed. The condition collected and
judged is s = 1.

The model is R6 exactly as ``predictions_r6.py`` builds it, by calling its
own functions: the same development data, fit and parameter draws, the same
table resampling, and the cell-effect SDs of the R6 predictions file
(``sigma_cell_final``, the leave-one-out values). As a check, W30 is
re-simulated with the same seeds and must give the R6 bands of K20 and D20
bit for bit.

For each of the 2,000 panels the parameter set (GLMM draw and table
resample), the effect of each new question and the cell effect are drawn once
and shared by every read level s; the process noise (round 0, every
transition, invalid outputs) is drawn independently for each s. The
difference of two arms in a panel is therefore the effect of s under one
parameter set, with the question and cell effects in common. Sensitivity
(reported, never primary): question effects shared, cell effect drawn
independently per arm.

Usage: ``python predictions_new_questions.py PREDICTIONS_R6.json OUT.json
[workers]``, with the data directory in ``E035_MODEL_DATA``. Reads
development data only (through ``predictions_r6``), the R6 predictions file
and the calendars.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predictions_r6 as P6
from predictions_r6 import r2, r4

# Upper-case names follow the notation of the model (K, Y, D, X, ...).
# ruff: noqa: N803, N806, N812

HERE = Path(__file__).resolve().parent

PANELS = 2000
S_LEVELS = (1, 2, 4, 10)
PAIRS = ((1, 4), (2, 10), (1, 2), (4, 10))
QFILE = r2.DATA / "questions" / "new-30-questions.json"
CALS = {s: P6.CALENDARS / f"V6-s{s}.json" for s in S_LEVELS}
TID = (
    {"W30": 5}
    | {f"V6-s{s}": 600 + s for s in S_LEVELS}
    | {f"V6-s{s}#indep": 700 + s for s in S_LEVELS}
)
WIDTH_MAX = 0.45


def stack(store: dict, target: str, nq: int) -> dict:
    """Stack the simulated questions of one target."""
    K, YI, YC, AH = (
        np.stack([store[("R6", target, j)][i] for j in range(nq)], axis=1) for i in range(4)
    )
    return {"K": K, "YI": YI, "YC": YC, "D": YI - YC, "AH": AH}


def rule(
    x: np.ndarray,
    centre: float,
    lo: float,
    hi: float,
    refs: dict,
    step: float,
    span: tuple[float, float],
) -> dict:
    """The level criterion applied to simulated observations x of the target.

    Positive: inside [lo, hi], strictly closer to the centre than to every reference, width at most
    0.45. Also the window of observed values that would be positive (grid of ``step``).
    """
    inside = (x >= lo) & (x <= hi)
    beats = np.ones_like(inside)
    each = {}
    for n, v in refs.items():
        b = np.abs(x - centre) < np.abs(x - v)
        each[n] = float(b.mean())
        beats &= b
    ok_w = hi - lo <= WIDTH_MAX
    grid = np.arange(round(span[0] / step), round(span[1] / step) + 1) * step
    ok = (grid >= lo) & (grid <= hi)
    for v in refs.values():
        ok &= np.abs(grid - centre) < np.abs(grid - v)
    win = [float(grid[ok].min()), float(grid[ok].max())] if ok.any() else None
    return {
        "width_ok": bool(ok_w),
        "p_inside": float(inside.mean()),
        "p_beats_each_reference": each,
        "p_beats_all_references": float(beats.mean()),
        "p_positive": float((inside & beats).mean()) if ok_w else 0.0,
        "positive_window": win,
    }


def evaluate(x: np.ndarray, summ: dict, refs: dict, step: float, span: tuple[float, float]) -> dict:
    """The criterion if R6 were exact, and if the truth were each reference.

    (a) x as observed; (b) R6's simulated distribution of the target shifted so that its mean is the
    reference's value.
    """
    c, lo, hi = summ["centre"], summ["lo"], summ["hi"]
    a = rule(x, c, lo, hi, refs, step, span)
    b = {n: rule(x - c + v, c, lo, hi, refs, step, span)["p_positive"] for n, v in refs.items()}
    return {"if_R6_exact": a, "p_positive_if_truth_is_reference": b}


def logscore_if_pooled_truth(dist: list, dref: dict, N: int, P: int) -> dict:
    """Probability of each log-score verdict if the pooled development distribution were true.

    Each question's carriers at round 20 are drawn from that reference; the verdict code is R6's.
    """
    rng = np.random.default_rng(P6.ss(78))
    pooled = np.asarray(dref["pooled_development"])
    X = rng.choice(N + 1, size=(P, len(dist)), p=pooled / pooled.sum())
    return P6.logscore_power(X, dist, dref, N)


def logscore_if_persistence_truth(
    dist: list, dref: dict, obs: dict, cells: list, N: int, P: int
) -> dict:
    """The same, with the truth drawn from the most similar development conditions.

    The carriers at round 20 of their pooled question-runs, smoothed as the reference: a world in
    which the new condition looks like the nearest old one.
    """
    xs = [x for c in cells for x in obs[c]["carriers_final"].values()]
    pr = P6.smooth(np.bincount(np.array(xs), minlength=N + 1), len(xs))
    rng = np.random.default_rng(P6.ss(79))
    X = rng.choice(N + 1, size=(P, len(dist)), p=pr / pr.sum())
    return P6.logscore_power(X, dist, dref, N) | {
        "truth_cells": cells,
        "truth_question_runs": len(xs),
    }


def main() -> None:
    """Fit, simulate and write the predictions."""
    sealed_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    t0 = time.time()
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    sealed = json.loads(sealed_path.read_text())
    sigma_cell = sealed["sigma_cell_final"]
    ctx = mp.get_context("fork")
    M = P6.build(0, None, PANELS, "R6")
    P6.ST["models"] = {"R6": M}
    P6.ST["model_id"] = {"R6": 0}
    print(f"fit done {time.time() - t0:.0f}s", flush=True)
    with ctx.Pool(workers) as pool:
        picks = P6.table_picks(M["counts"], PANELS, 0)
        M["tabs"] = pool.map(P6._probs_job, [("R6", p) for p in picks], chunksize=8)
    print(f"tables done {time.time() - t0:.0f}s", flush=True)
    cals = {"W30": json.loads(P6.CAL["W30"].read_text())}
    for s in S_LEVELS:
        c = json.loads(CALS[s].read_text())
        assert (c["N"], c["r"], c["s"], c["seed"], c["rounds"]) == (30, 4, s, 20261119, 20)
        assert c["questions_file_sha256"] == hashlib.sha256(QFILE.read_bytes()).hexdigest()
        cals[f"V6-s{s}"] = cals[f"V6-s{s}#indep"] = c
    qids = {n: [q["id"] for q in c["questions"]] for n, c in cals.items()}
    qv6 = qids["V6-s1"]
    assert all(qids[f"V6-s{s}"] == qv6 for s in S_LEVELS)
    assert len(qv6) == 30
    assert not any(q in M["te"][n]["means"] for q in qv6 for n in ("acq", "drop"))
    effects = {
        ("R6", "W30"): r4.draw_task_effects(
            qids["W30"], M["te"], M["glmm"], np.random.default_rng(P6.ss(2, 5)), sigma_cell
        )
    }
    # V6: question effects of the new questions (r4.draw_task_effects with the cell part set to
    # zero), one draw per panel.
    qpart = r4.draw_task_effects(
        qv6, M["te"], M["glmm"], np.random.default_rng(P6.ss(300)), {"acq": 0.0, "drop": 0.0}
    )
    rc = np.random.default_rng(P6.ss(301))
    cell = {
        "acq": rc.standard_normal(PANELS) * sigma_cell["acq"],
        "drop": rc.standard_normal(PANELS) * sigma_cell["drop"],
    }
    shared = [(a + cell["acq"], d + cell["drop"]) for a, d in qpart]
    for s in S_LEVELS:
        effects[("R6", f"V6-s{s}")] = shared
        ri = np.random.default_rng(P6.ss(302, s))
        ci = {
            "acq": ri.standard_normal(PANELS) * sigma_cell["acq"],
            "drop": ri.standard_normal(PANELS) * sigma_cell["drop"],
        }
        effects[("R6", f"V6-s{s}#indep")] = [(a + ci["acq"], d + ci["drop"]) for a, d in qpart]
    P6.ST.update({"cals": cals, "effects": effects, "target_id": TID})
    jobs = [("R6", t, j, PANELS) for t in TID for j in range(len(qids[t]))]
    print(f"{len(jobs)} simulation jobs", flush=True)
    store = {}
    with ctx.Pool(workers) as pool:
        for job, K, YI, YC, AH in pool.imap_unordered(P6._sim_job, jobs, chunksize=1):
            store[job[:3]] = (K, YI, YC, AH)
    print(f"simulations done {time.time() - t0:.0f}s", flush=True)

    # --- reproduction check on W30 (sealed seeds)
    w = stack(store, "W30", 30)
    chk = {k: r2.summary(w[a][:, :, 20].astype(float)) for k, a in (("K20", "K"), ("D20", "D"))}
    sw = sealed["targets"]["R6"]["W30"]
    repro = {k: {x: [chk[k][x], sw[k][x]] for x in ("centre", "lo", "hi")} for k in chk}
    exact = all(chk[k][x] == sw[k][x] for k in chk for x in ("centre", "lo", "hi"))
    print("W30 reproduction exact:", exact, json.dumps(repro), flush=True)
    del w

    obs = P6.observed_dev()
    dref = P6.distribution_reference(obs, 30)
    res = {
        "what": "R6 predictions for the candidate designs of V6; not sealed",
        "started": started,
        "panels": PANELS,
        "seed": P6.SEED,
        "numpy": np.__version__,
        "sigma_cell": sigma_cell,
        "w30_reproduction": {"exact": exact, "values_new_vs_sealed": repro},
        "convention_pairs": (
            "Per panel: parameter set (GLMM draw, table resample), effects of the 30 new "
            "questions and the cell effect drawn once and shared by all read levels s; process "
            "noise independent per s. Sensitivity: question effects shared, cell effect "
            "independent per arm."
        ),
        "panel": {
            "questions_file": "questions/new-30-questions.json",
            "sha256": hashlib.sha256(QFILE.read_bytes()).hexdigest(),
            "ids": qv6,
        },
        "calendars_sha256": {
            f"V6-s{s}": hashlib.sha256(CALS[s].read_bytes()).hexdigest() for s in S_LEVELS
        },
        "code_sha256": {
            f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
            for f in ("predictions_new_questions.py", "predictions_r6.py", "r6.py")
        },
        "sealed_r6_sha256": hashlib.sha256(sealed_path.read_bytes()).hexdigest(),
        "distribution_reference": {
            k: dref[k] for k in ("cells", "question_runs", "pooled_development")
        },
        "single": {},
        "pairs": {},
        "pairs_sensitivity_independent_cell_effect": {},
    }
    sims = {s: stack(store, f"V6-s{s}", 30) for s in S_LEVELS}
    simi = {s: stack(store, f"V6-s{s}#indep", 30) for s in S_LEVELS}
    refs = {s: P6.plan_references(obs, 30, s) for s in S_LEVELS}
    for s in S_LEVELS:
        sim = sims[s]
        T, X = P6.block_of(sim, 30, qv6)
        T["references"] = refs[s]
        T["plan"] = {}
        for lab, arr, span in (
            ("K20", sim["K"][:, :, 20], (0.0, 1.0)),
            ("D20", sim["D"][:, :, 20], (-1.0, 1.0)),
        ):
            rv = {n: r[lab] for n, r in refs[s].items() if r is not None}
            T["plan"][lab] = evaluate(arr.mean(axis=1).astype(float), T[lab], rv, 1 / 900, span)
        dist = [T["carriers_distribution"][q] for q in qv6]
        T["log_score_power_if_R6_exact"] = P6.logscore_power(X, dist, dref, 30)
        T["log_score_if_truth_is_pooled_development"] = logscore_if_pooled_truth(
            dist, dref, 30, 500
        )
        T["log_score_if_truth_is_persistence_distribution"] = logscore_if_persistence_truth(
            dist, dref, obs, refs[s]["persistence"]["cells"], 30, 500
        )
        res["single"][f"s{s}"] = T
        print(
            f"s={s}",
            json.dumps(
                {
                    k: [round(T[k][x], 3) for x in ("centre", "lo", "hi", "width")]
                    for k in ("K20", "D20", "K10")
                }
            ),
            "refs",
            {n: (None if r is None else round(r["K20"], 4)) for n, r in refs[s].items()},
            "P+ R6",
            round(T["plan"]["K20"]["if_R6_exact"]["p_positive"], 3),
            "P+ ref",
            T["plan"]["K20"]["p_positive_if_truth_is_reference"],
            "LS",
            T["log_score_power_if_R6_exact"]["positive"],
            T["log_score_if_truth_is_pooled_development"]["positive"],
            T["log_score_if_truth_is_persistence_distribution"]["positive"],
            flush=True,
        )
    for sa, sb in PAIRS:
        for key, src in (("pairs", sims), ("pairs_sensitivity_independent_cell_effect", simi)):
            A, Bm = src[sa], src[sb]
            blk = {"s_a": sa, "s_b": sb, "runs": 2 * 2 * 30}
            for lab, arr in (
                ("K20", A["K"][:, :, 20] - Bm["K"][:, :, 20]),
                ("D20", A["D"][:, :, 20] - Bm["D"][:, :, 20]),
                ("K10", A["K"][:, :, 10] - Bm["K"][:, :, 10]),
                ("K6", A["K"][:, :, 6] - Bm["K"][:, :, 6]),
            ):
                blk[lab] = r2.summary(arr.astype(float))
            ka, kb = A["K"][:, :, 20].mean(axis=1), Bm["K"][:, :, 20].mean(axis=1)
            blk["corr_arms_K20"] = float(np.corrcoef(ka, kb)[0, 1])
            blk["p_K20_diff_same_sign_as_centre"] = float(
                (np.sign(ka - kb) == np.sign(blk["K20"]["centre"])).mean()
            )
            if key == "pairs":
                blk["references"] = {}
                blk["plan"] = {}
                for lab, span in (("K20", (-1.0, 1.0)), ("D20", (-1.0, 1.0))):
                    rv = {}
                    for n in ("persistence", "constant", "interpolation"):
                        ra, rb = refs[sa][n], refs[sb][n]
                        if ra is not None and rb is not None:
                            rv[n] = ra[lab] - rb[lab]
                    blk["references"][lab] = {
                        n: {
                            "value": v,
                            "rule": f"{n}(s={sa}) - {n}(s={sb})",
                            "cells_a": refs[sa][n]["cells"],
                            "cells_b": refs[sb][n]["cells"],
                        }
                        for n, v in rv.items()
                    }
                    blk["references"][lab + "_not_applicable"] = [
                        n for n in ("persistence", "constant", "interpolation") if n not in rv
                    ]
                    x = (
                        (
                            A[lab[0] if lab == "K20" else "D"][:, :, 20]
                            - Bm[lab[0] if lab == "K20" else "D"][:, :, 20]
                        )
                        .mean(axis=1)
                        .astype(float)
                    )
                    blk["plan"][lab] = evaluate(x, blk[lab], rv, 1 / 900, span)
            res[key][f"s{sa}-s{sb}"] = blk
        p = res["pairs"][f"s{sa}-s{sb}"]
        q = res["pairs_sensitivity_independent_cell_effect"][f"s{sa}-s{sb}"]
        print(
            f"pair s{sa}-s{sb}",
            [round(p["K20"][x], 3) for x in ("centre", "lo", "hi", "width")],
            "corr",
            round(p["corr_arms_K20"], 2),
            "refs",
            {n: round(v["value"], 4) for n, v in p["references"]["K20"].items()},
            "P+ R6",
            round(p["plan"]["K20"]["if_R6_exact"]["p_positive"], 3),
            "P+ ref",
            p["plan"]["K20"]["p_positive_if_truth_is_reference"],
            "| indep cell",
            [round(q["K20"][x], 3) for x in ("centre", "lo", "hi", "width")],
            flush=True,
        )
    res["seconds"] = round(time.time() - t0, 1)
    with out.open("x") as fh:
        fh.write(json.dumps(res, indent=1) + "\n")
    print(f"total {res['seconds']}s")


if __name__ == "__main__":
    main()
