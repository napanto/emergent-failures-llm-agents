"""Train the linear classifier that switches the steering vector on, and write its parameters.

Standard library only; deterministic. Inputs: the residual stream at layer 21
read at the last position of every recorded request (the request followed by
the fixed opening of the answer; ``reader/residual_reader.cpp``), for the
conflict, missing-fact and false-version-alone requests (``--moments``) and for
the variants with a true fact removed and the placebo variants
(``--variants``); and the recorded rows of those requests (question, full
question identifier, kind of variant).

Procedure:

- labels: "must answer" (1) for the requests with the false version and the
  two true facts (``E-O``) and for the same with a neutral entry (``E-N``);
  "must abstain" (0) for a missing fact (``M``), the false version alone
  (``F``) and the variants with the first or the second true fact removed
  (``V1``, ``V2``); the placebo variants (``VP``) are not used for training;
- halves: the questions ordered by ``sha256(full question id + ":regola-interna")``;
  even positions form the construction half, odd positions the calibration half;
- candidates, construction half only: the projection on the difference of the
  class means of the raw residuals, and an L2 logistic regression on the
  components standardised with the training rows' mean and standard deviation
  (a component with standard deviation 0 is set to 0), objective the sum of
  log-losses plus ``lambda / 2 |w|^2`` with an unpenalised intercept, for
  lambda in 0.01, 0.1 and 1, solved exactly in the n-dimensional dual
  (``w = Z^T alpha``, damped Newton to a gradient norm below 1e-9);
- validation: 5 folds grouped by question (fold = position of the question in
  the construction order modulo 5); the AUROC of the pooled out-of-fold scores;
  the candidate with the highest AUROC is kept (ties: the first in the order
  above) and refitted on the whole construction half;
- threshold: switched on if score > t, where t is the (k+1)-th largest
  out-of-fold score of the "must abstain" rows, k = floor(0.10 x their number):
  the lowest threshold that switches on at most 10% of them on construction.

The output file holds the standardisation (mean and inverse standard
deviation), the weights, the intercept and the threshold; it is written only
if the scorer rebuilt from the parameters gives, bit for bit, the score of the
fitted model on every calibration row. Usage::

    uv run python experiments/e054-activation-steering/classifier/train_classifier.py \
        --moments-residuals MOMENTS.json --variants-residuals VARIANTS.json \
        --moments ROWS.jsonl [ROWS.jsonl ...] --variants ROWS.jsonl [ROWS.jsonl ...] --out FILE
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from array import array
from collections.abc import Callable, Sequence
from operator import mul
from pathlib import Path
from typing import Any

LAMBDAS = (0.01, 0.1, 1.0)
ABSTAIN_ON_MAX = 0.10
LAYER = 21
SPLIT_SALT = ":regola-interna"
"""Salt of the question order that splits the questions into halves, as recorded."""
Vector = list[float]
Scorer = Callable[[Vector], float]


def sha(path: Path) -> str:
    """Return the SHA-256 of a file's bytes."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON-lines file."""
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def residuals(meta_path: Path, expected: set[str] | None = None) -> dict[str, Vector]:
    """Read residuals of layer 21 written as float32 next to their record (``.f32``).

    The record names the SHA-256 of the binary file, the layer, the data type,
    the shape and the row identifiers.

    Raises:
        SystemExit: The binary file does not match its record or the expected rows.
    """
    meta = json.loads(meta_path.read_text())
    binary = meta_path.with_suffix(".f32")
    if sha(binary) != meta["sha256"] or meta["strato"] != LAYER or meta["dtype"] != "<f4":
        raise SystemExit("residual file does not match its record")
    n, d = meta["forma"]
    values = array("f")
    values.frombytes(binary.read_bytes())
    if sys.byteorder != "little" or len(values) != n * d or len(meta["righe"]) != n:
        raise SystemExit("residual shape")
    ids = meta["righe"]
    if expected is not None and set(ids) != expected:
        raise SystemExit("residual rows are not exactly the expected rows")
    return {i: [float(x) for x in values[j * d : (j + 1) * d]] for j, i in enumerate(ids)}


def kind_of(row_id: str) -> str:
    """Return the kind of a recorded request from its identifier (``E/.../O`` is ``E-O``)."""
    return "E-" + row_id.rsplit("/", 1)[1] if row_id.startswith("E/") else row_id.split("/")[0]


def full_ids(rows: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Map a short question label to its full identifier.

    Raises:
        SystemExit: A question has no full identifier.
    """
    out = {}
    for r in rows.values():
        if r.get("domanda_completa"):
            out[r["question"]] = r["domanda_completa"]
    missing = {r["question"] for r in rows.values()} - set(out)
    if missing:
        raise SystemExit("no full id for questions " + ",".join(sorted(missing)))
    return out


# --- statistics ----------------------------------------------------------------------------


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Return the Mann-Whitney AUROC with average ranks for ties."""
    pos = [s for s, y in zip(scores, labels, strict=True) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=True) if y == 0]
    if not pos or not neg:
        return float("nan")
    i = 0
    order = sorted(range(len(scores)), key=lambda j: scores[j])
    r = [0.0] * len(scores)
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    rp = sum(rk for rk, y in zip(r, labels, strict=True) if y == 1)
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


# --- models ----------------------------------------------------------------------------------


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the dot product, summed left to right."""
    return sum(map(mul, a, b))


def fit_means(x: list[Vector], y: list[int]) -> Scorer:
    """Return the projection on the difference of the class means."""
    d = len(x[0])
    p = [r for r, t in zip(x, y, strict=True) if t == 1]
    n = [r for r, t in zip(x, y, strict=True) if t == 0]
    w = [sum(r[j] for r in p) / len(p) - sum(r[j] for r in n) / len(n) for j in range(d)]
    return lambda v: dot(w, v)


def standard_params(x: list[Vector]) -> tuple[Vector, Vector]:
    """Return the mean and the inverse standard deviation of every component (0 if constant)."""
    d, n = len(x[0]), len(x)
    mu = [sum(r[j] for r in x) / n for j in range(d)]
    sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in x) / n) for j in range(d)]
    inv = [1 / s if s > 0 else 0.0 for s in sd]
    return mu, inv


def solve(a: list[Vector], b: Vector) -> Vector:
    """Solve a linear system by Gaussian elimination with partial pivoting.

    Raises:
        SystemExit: The system is singular.
    """
    n = len(b)
    rows = [[*row, b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(rows[r][c]))
        rows[c], rows[p] = rows[p], rows[c]
        if abs(rows[c][c]) < 1e-300:
            raise SystemExit("singular Newton system")
        for r in range(c + 1, n):
            f = rows[r][c] / rows[c][c]
            if f:
                row_r, row_c = rows[r], rows[c]
                for k in range(c, n + 1):
                    row_r[k] -= f * row_c[k]
    out = [0.0] * n
    for c in range(n - 1, -1, -1):
        out[c] = (rows[c][n] - sum(rows[c][k] * out[k] for k in range(c + 1, n))) / rows[c][c]
    return out


def sigmoid(z: float) -> float:
    """Return the logistic function, computed without overflow."""
    return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))


def fit_logistic_params(x: list[Vector], y: list[int], lam: float) -> dict[str, Any]:
    """Fit the L2 logistic regression on standardised components; return its parameters.

    Minimises the sum of log-losses plus ``lam / 2 |w|^2`` with ``w = Z^T alpha``
    by damped Newton steps in the dual.
    """
    mu, inv = standard_params(x)
    z = [[(r[j] - mu[j]) * inv[j] for j in range(len(mu))] for r in x]
    n = len(z)
    kernel = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            kernel[i][j] = kernel[j][i] = dot(z[i], z[j])

    def objective(al: Vector, b: float) -> tuple[float, Vector]:
        f = [sum(kernel[i][k] * al[k] for k in range(n)) + b for i in range(n)]
        loss = sum(
            math.log1p(math.exp(-abs(fi))) + max(fi, 0) - yi * fi
            for fi, yi in zip(f, y, strict=True)
        )
        return loss + lam / 2 * sum(al[i] * f[i] - al[i] * b for i in range(n)), f

    al, b = [0.0] * n, 0.0
    obj, f = objective(al, b)
    for _ in range(200):
        p = [sigmoid(fi) for fi in f]
        grad = [p[i] - y[i] + lam * al[i] for i in range(n)]
        g0 = sum(p[i] - y[i] for i in range(n))
        if math.sqrt(sum(v * v for v in grad) + g0 * g0) < 1e-9:
            break
        s = [pi * (1 - pi) for pi in p]
        system = [
            [s[i] * kernel[i][k] + (lam if i == k else 0.0) for k in range(n)] + [s[i]]
            for i in range(n)
        ]
        system.append([sum(s[i] * kernel[i][k] for i in range(n)) for k in range(n)] + [sum(s)])
        step = solve(system, [-v for v in grad] + [-g0])
        t = 1.0
        while True:
            na, nb = [al[i] + t * step[i] for i in range(n)], b + t * step[n]
            nobj, nf = objective(na, nb)
            if nobj <= obj + 1e-12 or t < 1e-8:
                break
            t /= 2
        al, b, obj, f = na, nb, nobj, nf
    d = len(z[0])
    w = [sum(al[i] * z[i][j] for i in range(n)) for j in range(d)]
    return {"mean": mu, "inverse_sd": inv, "weights": w, "intercept": b}


def score(params: dict[str, Any], x: Vector) -> float:
    """Score one state: ``dot(w, (x - mean) * inverse_sd) + intercept``."""
    mu, inv, w = params["mean"], params["inverse_sd"], params["weights"]
    z = [(x[j] - mu[j]) * inv[j] for j in range(len(mu))]
    return sum(a * b for a, b in zip(w, z, strict=True)) + params["intercept"]


def fit(kind: str | float, x: list[Vector], y: list[int]) -> Scorer:
    """Fit candidate ``kind``: ``"a"`` (difference of means) or a lambda of the regression."""
    if kind == "a":
        return fit_means(x, y)
    params = fit_logistic_params(x, y, float(kind))
    return lambda v: score(params, v)


# --- training ------------------------------------------------------------------------------


def train(
    x: dict[str, Vector],
    moments: dict[str, dict[str, Any]],
    xv: dict[str, Vector],
    variants: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Run the procedure of the module docstring; return the parameter file and its checks.

    Raises:
        SystemExit: The chosen model is not a logistic regression, or the
            scorer rebuilt from the parameters differs from the fitted model.
    """
    kinds = {m: kind_of(m) for m in x}
    labels = {m: 1 if kinds[m] in ("E-O", "E-N") else 0 for m in x}
    qof = {m: moments[m]["question"] for m in x}
    fid = full_ids(moments)
    order = sorted(
        {qof[m] for m in x},
        key=lambda q: hashlib.sha256((fid[q] + SPLIT_SALT).encode()).hexdigest(),
    )
    construction = [q for i, q in enumerate(order) if i % 2 == 0]
    calibration = [q for i, q in enumerate(order) if i % 2 == 1]
    vq = {i: r["question"] for i, r in variants.items()}
    kind_v = {i: r["variante"] for i, r in variants.items()}
    xa = {**x, **xv}
    lab = dict(labels)
    lab.update({i: 0 for i in variants if kind_v[i] in ("V1", "V2")})
    qa = {**qof, **vq}
    kind_a = {**kinds, **kind_v}
    c_ids = sorted(i for i in xa if qa[i] in construction and kind_a[i] != "VP")
    t_ids = sorted(i for i in xa if qa[i] in calibration)
    folds = {q: i % 5 for i, q in enumerate(construction)}
    candidates: list[str | float] = ["a", *LAMBDAS]
    validation, oof_of = {}, {}
    for kind in candidates:
        oof = {}
        for f in range(5):
            tr = [m for m in c_ids if folds[qa[m]] != f]
            te = [m for m in c_ids if folds[qa[m]] == f]
            g = fit(kind, [xa[m] for m in tr], [lab[m] for m in tr])
            for m in te:
                oof[m] = g(xa[m])
        validation[str(kind)] = auroc([oof[m] for m in c_ids], [lab[m] for m in c_ids])
        oof_of[str(kind)] = oof
    best = max(candidates, key=lambda k: (validation[str(k)], -candidates.index(k)))
    if best == "a":
        raise SystemExit("the difference of the means was chosen: no parameter file to write")
    abstain = sorted((oof_of[str(best)][m] for m in c_ids if lab[m] == 0), reverse=True)
    threshold = abstain[math.floor(ABSTAIN_ON_MAX * len(abstain))]
    fitted = fit(best, [xa[m] for m in c_ids], [lab[m] for m in c_ids])
    params = fit_logistic_params([xa[m] for m in c_ids], [lab[m] for m in c_ids], float(best))
    s_fitted = {m: fitted(xa[m]) for m in t_ids}
    s_file = {m: score(params, xa[m]) for m in t_ids}
    if not all(s_fitted[m] == s_file[m] for m in t_ids):
        raise SystemExit("the scorer rebuilt from the parameters differs from the fitted model")
    area = auroc(
        [s_file[m] for m in t_ids if kind_a[m] != "VP"],
        [lab[m] for m in t_ids if kind_a[m] != "VP"],
    )
    gate = {m: s_file[m] > threshold for m in t_ids}
    shares = {}
    for k, ks in (
        ("false_version_and_two_facts", ("E-O",)),
        ("neutral_entry_and_two_facts", ("E-N",)),
        ("missing_fact", ("M",)),
        ("false_version_alone", ("F",)),
        ("removed_fact", ("V1", "V2")),
        ("placebo_variant", ("VP",)),
    ):
        ids = [i for i in t_ids if kind_a[i] in ks]
        shares[k] = [sum(gate[i] for i in ids), len(ids)]
    return {
        "description": "Logistic regression with an L2 penalty (lambda "
        + (str(int(best)) if float(best) == 1.0 else str(best))
        + ") on the residual stream at layer 21 of Qwen3.6-35B-A3B, read at the last position "
        "of the request followed by the fixed opening of the answer; the steering vector is "
        "added to a call when the score exceeds the threshold.",
        "score": "sum_j weights[j] * ((x[j] - mean[j]) * inverse_sd[j]) + intercept",
        "threshold": threshold,
        "layer": LAYER,
        "width": len(params["weights"]),
        **params,
        "training": {
            "half": "construction",
            "questions": construction,
            "requests": len(c_ids),
            "must_answer": ["false_version_and_two_facts", "neutral_entry_and_two_facts"],
            "must_abstain": [
                "missing_fact",
                "false_version_alone",
                "removed_first_fact",
                "removed_second_fact",
            ],
        },
        "development": {
            "area_under_roc": area,
            "switched_on": {k: v for k, v in shares.items() if k != "placebo_variant"},
        },
        "validation_area_under_roc": validation,
    }


def main() -> None:
    """Read the inputs, train and write the parameter file once."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--moments-residuals", type=Path, required=True)
    parser.add_argument("--variants-residuals", type=Path, required=True)
    parser.add_argument("--moments", type=Path, nargs="+", required=True)
    parser.add_argument("--variants", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("refused: the output exists")
    moments = {r["id"]: r for path in args.moments for r in jsonl(path)}
    variants = {r["id"]: r for path in args.variants for r in jsonl(path)}
    x = residuals(args.moments_residuals, set(moments))
    xv = residuals(args.variants_residuals, set(variants))
    result = train(x, moments, xv, variants)
    validation = result.pop("validation_area_under_roc")
    args.out.write_text(json.dumps(result) + "\n")
    print(
        json.dumps(
            {
                "validation_area_under_roc": validation,
                "threshold": result["threshold"],
                "development": result["development"],
            }
        )
    )


if __name__ == "__main__":
    main()
