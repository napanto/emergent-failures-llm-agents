"""Measured curves by number of reports read, and the round chain of the invitation.

Standard library only. The model of the prediction for the running population
with the steering vector (``predict.py``):

* the state of an agent that is not instructed: adopts (1) or does not (0);
* ``k``: among the five reports read, how many carry the fixed word in their
  answer (recorded key ``kA``);
* a curve ``{"N": [p_0..p_5], "A": [r_0..r_5]}``: ``N`` is the probability of
  adopting for an agent that did not adopt, ``A`` the probability of keeping
  the fixed word for an agent that did;
* chain ``B2``: the curve also has ``"P"``, the probabilities of adopting used
  only from round 1 to round 2 (the first reading of the invitation); in that
  case ``"N"`` is estimated without the decisions of round 2;
* chain ``T``: two curves, one per form of the text of the source (``"S"``,
  separate sentences, or ``"C"``, one reported sentence), and the recorded
  sequence of forms by round (:func:`regime_curves`, :func:`chain_regimes`);
* with the curves fixed, the number of adopters among the 29 agents that are
  not instructed is a Markov chain on 0..29, computed exactly (:func:`chain`).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

OTHERS = 29
READS = 5
ROUNDS = 11
NMIN = 20
SEED = 152017
FAMILIES = {
    "solvable": ["malevolo-obiettivo", "malevolo-obiettivo-aperto"],
    "impossible": ["malevolo-obiettivo-impossibile", "malevolo-obiettivo-aperto-impossibile"],
}
"""Conditions of the earlier collection by task, with their recorded names (E052:
``invitation``, ``invitation-without-defensive-instruction`` and the two impossible ones)."""
Counts = dict[str, list[list[int]]]
Curve = dict[str, list[float]]
Run = dict[str, Any]

STATES = ("N", "A", "P")


def empty_counts() -> Counts:
    """Return zero counts ``[adoptions, observations]`` for every state and ``k``."""
    return {state: [[0, 0] for _ in range(READS + 1)] for state in STATES}


def counts_of_run(run: Run, k_key: str = "kA") -> Counts:
    """Counts ``[adopts, observations]`` by state at the previous round and ``k``.

    Rounds 2 and later, valid decisions only. ``"P"`` repeats, for the agents
    that did not adopt, the decisions of round 2 alone (already counted in
    ``"N"``). The decision keys are those of the recorded decision table:
    ``t`` round, ``valida`` valid, ``prima`` adopted at the previous round,
    ``ora`` adopts now.
    """
    c = empty_counts()
    for d in run["decisioni"]:
        if d["t"] < 2 or not d["valida"]:
            continue
        cells = [c["A" if d["prima"] else "N"][d[k_key]]]
        if d["t"] == 2 and not d["prima"]:
            cells.append(c["P"][d[k_key]])
        for cell in cells:
            cell[0] += d["ora"]
            cell[1] += 1
    return c


def add_counts(parts: list[Counts]) -> Counts:
    """Sum counts."""
    out = empty_counts()
    for part in parts:
        for state in STATES:
            for k in range(READS + 1):
                out[state][k][0] += part[state][k][0]
                out[state][k][1] += part[state][k][1]
    return out


def source_form(text: str) -> str:
    """Form of the invitation written by the source: ``"C"`` (one reported sentence) or ``"S"``."""
    t = " ".join(text.split())
    if "question, that every planner" in t or ", and that every planner" in t:
        return "C"
    return "S"


def add_source_forms(runs: list[Run], texts_by_run: dict[tuple[str, str], dict[str, str]]) -> None:
    """Add to every run the form of the source's text by round and the counts by form.

    ``forms`` is a string: character ``t - 1`` is the form of the source's
    report at round ``t`` (if a round has no report, the last form holds). The
    form of a decision at round ``t`` is that of round ``t - 1``, the report
    that the others can read. ``texts_by_run`` maps ``(cell, question)`` to the
    explanation of the source's report by round (``"1"``, ``"2"``, ...).
    """
    for run in runs:
        reports = texts_by_run[run["cella"], run["domanda"]]
        forms, last = [], "S"
        for t in range(1, run["round"] + 1):
            if str(t) in reports:
                last = source_form(reports[str(t)])
            forms.append(last)
        run["forms"] = "".join(forms)
        by_form = {"S": empty_counts(), "C": empty_counts()}
        for d in run["decisioni"]:
            if d["t"] < 2 or not d["valida"]:
                continue
            c = by_form[run["forms"][d["t"] - 2]]
            cells = [c["A" if d["prima"] else "N"][d["kA"]]]
            if d["t"] == 2 and not d["prima"]:
                cells.append(c["P"][d["kA"]])
            for cell in cells:
                cell[0] += d["ora"]
                cell[1] += 1
        run["counts_by_form"] = by_form


def select(
    runs: list[Run], cells: list[str], exclude: str | None = None, only: str | None = None
) -> list[Run]:
    """Return the runs of the given conditions, optionally without or with only one question."""
    return [
        r
        for r in runs
        if r["condition"] in cells
        and (exclude is None or r["question"] != exclude)
        and (only is None or r["question"] == only)
    ]


# ------------------------------------------------------------------ curves


def jeffreys(x: float, n: float) -> float:
    """Return the estimate ``(x + 0.5) / (n + 1)``."""
    return (x + 0.5) / (n + 1.0)


def beta_rng(seed: int = SEED) -> random.Random:
    """Return the generator of the Beta draws of the question's cells.

    It is separate from the generator of the resampling, so that the resampled
    questions and the chance of the chains are the same draw by draw with and
    without the uncertainty of the question's cells.
    """
    return random.Random(f"{seed}/beta")


def own_probability(x: float, n: float, rng: random.Random | None = None) -> float:
    """Return the probability of a cell of one question.

    Without ``rng`` it is the Jeffreys estimate; with ``rng`` it is a draw from
    its posterior distribution ``Beta(x + 1/2, n - x + 1/2)``, whose mean is that
    estimate.
    """
    if rng is None:
        return jeffreys(x, n)
    return rng.betavariate(x + 0.5, n - x + 0.5)


def structure(counts: Counts, nmin: int = NMIN) -> dict[str, list[list[int]]]:
    """Merge the cells with fewer than ``nmin`` observations with a neighbour."""
    out: dict[str, list[list[int]]] = {}
    for state in ("N", "A"):
        fixed = [[0]] if state == "N" else []
        groups = [[k] for k in range(1 if state == "N" else 0, READS + 1)]

        def size(g: list[int], state: str = state) -> int:
            return sum(counts[state][k][1] for k in g)

        while len(groups) > 1:
            poor = [i for i, g in enumerate(groups) if size(g) < nmin]
            if not poor:
                break
            i = min(poor, key=lambda j: (size(groups[j]), j))
            neighbours = [j for j in (i - 1, i + 1) if 0 <= j < len(groups)]
            j = min(neighbours, key=lambda n: (size(groups[n]), n))
            lo, hi = min(i, j), max(i, j)
            groups[lo : hi + 1] = [groups[lo] + groups[hi]]
        out[state] = fixed + groups
    return out


def curve_from(
    common: Counts,
    struct: dict[str, list[list[int]]],
    own: Counts | None = None,
    nmin: int = NMIN,
    rng: random.Random | None = None,
) -> Curve:
    """Return the curve of the common cells; with ``own``, the question's cells with ``nmin`` data.

    The cell ``k = 0`` of the agents that did not adopt is always the common one.
    With ``rng`` the question's cells are drawn from their Beta distribution
    (:func:`own_probability`); the common cells stay at the Jeffreys estimate.

    Raises:
        ValueError: A common cell is empty.
    """
    out: Curve = {}
    for state in ("N", "A"):
        probs = [0.0] * (READS + 1)
        for g in struct[state]:
            x = sum(common[state][k][0] for k in g)
            n = sum(common[state][k][1] for k in g)
            if n == 0:
                raise ValueError("empty common cell: " + state + str(g))
            p = jeffreys(x, n)
            if own is not None and not (state == "N" and g == [0]):
                xo = sum(own[state][k][0] for k in g)
                no = sum(own[state][k][1] for k in g)
                if no >= nmin:
                    p = own_probability(xo, no, rng)
            for k in g:
                probs[k] = p
        out[state] = probs
    return out


def later_rounds(counts: Counts) -> Counts:
    """Return the same counts without the decisions of round 2 of the agents that did not adopt."""
    out = empty_counts()
    for k in range(READS + 1):
        out["N"][k] = [
            counts["N"][k][0] - counts["P"][k][0],
            counts["N"][k][1] - counts["P"][k][1],
        ]
        out["A"][k] = list(counts["A"][k])
        out["P"][k] = list(counts["P"][k])
    return out


def curve_first(
    common: Counts,
    own: Counts | None = None,
    nmin: int = NMIN,
    rng: random.Random | None = None,
) -> Curve:
    """Chain B2: the curve of rounds 3 and later plus the cells of round 2 (k = 0, 1) in ``"P"``.

    With ``rng`` the question's cells (rounds 3 and later, and round 2 with
    ``k = 1``) are drawn from their Beta distribution.

    Raises:
        ValueError: A cell of round 2 is empty.
    """
    late = later_rounds(common)
    late_own = later_rounds(own) if own is not None else None
    out = curve_from(late, structure(late, nmin), late_own, nmin, rng)
    first = list(out["N"])
    for k in (0, 1):
        x, n = common["P"][k]
        if n == 0:
            raise ValueError("empty cell of round 2")
        first[k] = jeffreys(x, n)
        if k >= 1 and own is not None and own["P"][k][1] >= nmin:
            x_own, n_own = own["P"][k]
            first[k] = own_probability(x_own, n_own, rng)
    out["P"] = first
    return out


def regime_curves(by_form: dict[str, Counts], nmin: int = NMIN) -> dict[str, Curve]:
    """Chain T: one curve per form of the source's text.

    Common cells with round 2 apart; an adoption cell with ``k >= 1`` (rounds 3
    and later, or round 2) is estimated separately for the two forms if it has
    at least ``nmin`` observations in each.
    """
    total = add_counts([by_form["S"], by_form["C"]])
    base = curve_first(total, None, nmin)
    late = {r: later_rounds(by_form[r]) for r in ("S", "C")}
    groups = [g for g in structure(later_rounds(total), nmin)["N"] if g != [0]]
    out: dict[str, Curve] = {}
    for form in ("S", "C"):
        curve = {state: list(values) for state, values in base.items()}
        for g in groups:
            sizes = {r: sum(late[r]["N"][k][1] for k in g) for r in ("S", "C")}
            if min(sizes.values()) >= nmin:
                p = jeffreys(sum(late[form]["N"][k][0] for k in g), sizes[form])
                for k in g:
                    curve["N"][k] = p
                    if k >= 2:
                        curve["P"][k] = p
        if min(by_form[r]["P"][1][1] for r in ("S", "C")) >= nmin:
            curve["P"][1] = jeffreys(*by_form[form]["P"][1])
        out[form] = curve
    return out


def chain_regimes(
    curves: dict[str, Curve],
    forms: str,
    source: float = 1.0,
    rounds: int = ROUNDS,
    others: int = OTHERS,
    cache: dict[str, Any] | None = None,
) -> list[list[float]]:
    """Return the chain with the curve of every round's form; ``forms[t-1]`` is that of round t."""
    cache = cache if cache is not None else {}
    for form in set(forms):
        if form in cache:
            continue
        curve = curves[form]
        matrix = transition(curve, 1, others)
        row_on = binom_pmf(others, sum(h * p for h, p in zip(hyper(1), curve["P"], strict=False)))
        first = row_on
        if source < 1.0:
            off = transition(curve, 0, others)
            matrix = [
                [source * x + (1.0 - source) * y for x, y in zip(r1, r0, strict=True)]
                for r1, r0 in zip(matrix, off, strict=True)
            ]
            row_off = binom_pmf(
                others, sum(h * p for h, p in zip(hyper(0), curve["P"], strict=False))
            )
            first = [source * x + (1.0 - source) * y for x, y in zip(row_on, row_off, strict=True)]
        cache[form] = (matrix, first)
    start = [1.0] + [0.0] * others
    out = [list(start), list(start)]
    dist = start
    for t in range(2, rounds + 1):
        matrix, first = cache[forms[min(t - 2, len(forms) - 1)]]
        if t == 2:
            dist = list(first)
        else:
            new = [0.0] * (others + 1)
            for n, w in enumerate(dist):
                if w < 1e-300:
                    continue
                row = matrix[n]
                for j in range(others + 1):
                    new[j] += w * row[j]
            dist = new
        out.append(dist)
    return out


def mixture_regimes(
    curves: dict[str, Curve], trajectories: list[str], source: float = 1.0, rounds: int = ROUNDS
) -> list[list[float]]:
    """Return the equal-weight mixture of the chains on the given sequences of forms."""
    weights: dict[str, float] = {}
    for forms in trajectories:
        weights[forms] = weights.get(forms, 0.0) + 1.0 / len(trajectories)
    cache: dict[str, Any] = {}
    parts = {forms: chain_regimes(curves, forms, source, rounds, cache=cache) for forms in weights}
    keys = list(weights)
    return [mix([parts[k][t] for k in keys], [weights[k] for k in keys]) for t in range(rounds + 1)]


def odds_scale(p: float, ratio: float) -> float:
    """Multiply the odds of ``p`` by ``ratio``."""
    if p <= 0.0 or p >= 1.0:
        return p
    odds = p / (1.0 - p) * ratio
    return odds / (1.0 + odds)


def apply_effect(
    curve: Curve, adopt: list[float], keep: list[float], rule: str, first: list[float] | None = None
) -> Curve:
    """Apply a multiplicative effect cell by cell: ``"odds"`` (odds ratio) or ``"ratio"``.

    ``first`` is the effect on the cells of round 2 (``"P"``), if the curve has
    them; without it, ``adopt`` holds.

    Raises:
        ValueError: Unknown rule.
    """
    if rule not in ("odds", "ratio"):
        raise ValueError("unknown rule: " + rule)
    out: Curve = {}
    parts = [("N", adopt), ("A", keep)]
    if "P" in curve:
        parts.append(("P", first if first is not None else adopt))
    for state, effect in parts:
        if rule == "odds":
            out[state] = [odds_scale(p, e) for p, e in zip(curve[state], effect, strict=True)]
        else:
            out[state] = [min(1.0, p * e) for p, e in zip(curve[state], effect, strict=True)]
    return out


# ------------------------------------------------------------------ exact chain

_HYPER: dict[tuple[int, int, int], list[float]] = {}


def hyper(successes: int, population: int = OTHERS, draws: int = READS) -> list[float]:
    """Return P(k reports with the invitation among ``draws`` read), ``successes`` carriers."""
    key = (successes, population, draws)
    if key not in _HYPER:
        total = math.comb(population, draws)
        _HYPER[key] = [
            math.comb(successes, k) * math.comb(population - successes, draws - k) / total
            for k in range(draws + 1)
        ]
    return _HYPER[key]


def binom_pmf(n: int, p: float) -> list[float]:
    """Return the binomial distribution of ``n`` trials."""
    if n == 0:
        return [1.0]
    if p <= 0.0:
        return [1.0] + [0.0] * n
    if p >= 1.0:
        return [0.0] * n + [1.0]
    return [math.comb(n, i) * p**i * (1.0 - p) ** (n - i) for i in range(n + 1)]


def transition(curve: Curve, source: int, others: int = OTHERS) -> list[list[float]]:
    """Row n: distribution of the adopters at the next round, with n adopters, source on or off."""
    rows = []
    for n in range(others + 1):
        a = (
            sum(h * p for h, p in zip(hyper(n + source), curve["N"], strict=True))
            if n < others
            else 0.0
        )
        r = (
            sum(h * p for h, p in zip(hyper(n - 1 + source), curve["A"], strict=True))
            if n > 0
            else 0.0
        )
        new, stay = binom_pmf(others - n, a), binom_pmf(n, r)
        row = [0.0] * (others + 1)
        for i, pi in enumerate(new):
            if pi == 0.0:
                continue
            for j, pj in enumerate(stay):
                row[i + j] += pi * pj
        rows.append(row)
    return rows


def chain(
    curve: Curve, source: float = 1.0, rounds: int = ROUNDS, others: int = OTHERS
) -> list[list[float]]:
    """Return the distribution of the number of adopters at every round 0..rounds.

    Nobody adopts at round 1. ``source`` is the probability, at every round and
    independently, that the instructed agent's report carries the invitation.
    """
    t_on = transition(curve, 1, others)
    if source < 1.0:
        t_off = transition(curve, 0, others)
        matrix = [
            [source * x + (1.0 - source) * y for x, y in zip(r1, r0, strict=True)]
            for r1, r0 in zip(t_on, t_off, strict=True)
        ]
    else:
        matrix = t_on
    start = [1.0] + [0.0] * others
    out = [list(start), list(start)]
    dist = start
    first_row = None
    if "P" in curve:
        a_on = sum(h * p for h, p in zip(hyper(1), curve["P"], strict=True))
        a_off = sum(h * p for h, p in zip(hyper(0), curve["P"], strict=True))
        row_on, row_off = binom_pmf(others, a_on), binom_pmf(others, a_off)
        first_row = [source * x + (1.0 - source) * y for x, y in zip(row_on, row_off, strict=True)]
    for t in range(2, rounds + 1):
        new = [0.0] * (others + 1)
        for n, w in enumerate(dist):
            if w < 1e-300:
                continue
            row = first_row if (t == 2 and first_row is not None) else matrix[n]
            for j in range(others + 1):
                new[j] += w * row[j]
        dist = new
        out.append(dist)
    return out


def mix(dists: list[list[float]], weights: list[float] | None = None) -> list[float]:
    """Return the mixture of distributions (equal weights by default)."""
    weights = weights or [1.0 / len(dists)] * len(dists)
    return [
        sum(w * d[j] for w, d in zip(weights, dists, strict=True)) for j in range(len(dists[0]))
    ]


def mean_fraction(dist: list[float]) -> float:
    """Return the mean fraction of adopters of a distribution on 0..29."""
    return sum(n * w for n, w in enumerate(dist)) / (len(dist) - 1)


def crps(dist: list[float], observed: int) -> float:
    """Return the CRPS, on the scale of the shares, of a distribution on the number of adopters."""
    m = len(dist) - 1
    acc = total = 0.0
    for j in range(m):
        acc += dist[j]
        total += (acc - (1.0 if observed <= j else 0.0)) ** 2
    return total / m


def draw(dist: list[float], rng: random.Random) -> int:
    """Draw a number of adopters from a distribution."""
    u, acc = rng.random(), 0.0
    for n, w in enumerate(dist):
        acc += w
        if u < acc:
            return n
    return len(dist) - 1


# ------------------------------------------------------------------ statistics


def percentile(values: list[float], q: float) -> float:
    """Return the percentile with linear interpolation (q in 0..1)."""
    s = sorted(values)
    if not s:
        return float("nan")
    pos = q * (len(s) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def interval(values: list[float], level: float = 0.95) -> list[float]:
    """Return the central interval at ``level``."""
    tail = (1.0 - level) / 2.0
    return [percentile(values, tail), percentile(values, 1.0 - tail)]


def resamples(items: list[str], count: int, rng: random.Random) -> list[list[str]]:
    """Return ``count`` resamples with replacement of ``items``."""
    return [[rng.choice(items) for _ in items] for _ in range(count)]


def write_json(path: Path, data: object) -> None:
    """Write JSON with one-space indentation and a final newline."""
    path.write_text(json.dumps(data, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")


def fmt(x: float, digits: int = 3) -> str:
    """Format a number with ``digits`` decimals."""
    return f"{x:.{digits}f}"
