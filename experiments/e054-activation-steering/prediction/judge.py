"""Judge the prediction, fixed before the data, against the running population with the vector.

Nothing is estimated again: the closed prediction (``predict.py``, output
``prediction.json``) is compared with the outcomes of the running population
(``results/invitation_population.json``: for every question and condition, how
many of the 29 agents that are not instructed have the fixed word in their
answer at round 11), and the verdicts are written. Quantities and rules, fixed
before the data:

- main: the paired difference by question, vector minus no vector, mean over
  the questions; confirmed if it lies inside the predicted 90% interval, has
  the predicted direction, and the model errs less than the two references
  (no change, and the reduction measured on the single re-executed requests);
- secondary: the levels of the conditions with and without the vector;
- random direction: the paired difference random direction minus no vector,
  predicted "no difference" (confirmed if its 95% interval contains 0);
- sensitivity: the main quantity on the held-out questions only.

Intervals of the observed quantities: 95%, paired resampling of whole
questions, 10,000 resamples, seed 152017. With ``--base-prediction`` (the
prediction of the condition without a vector closed beforehand by the
recorded run, recorded keys) the program also judges which of the chains B2
and T predicted the condition without a vector better, by the CRPS; with
``--source-texts`` (the recorded outcome file that holds the explanations of
the instructed agent's reports in the condition without a vector, key
``testi_della_fonte_braccio_base``) it adds the reading by the form of the
source's text. With ``--judged-arm random_direction`` the prediction is the
output of ``predict.py`` on the inputs summarised from the step-1 measures of
the random direction (``results/prediction_inputs_random_direction.json``): the
main rule is applied, unchanged, to the paired difference random direction
minus no vector, on all the questions and on the held-out ones. Usage::

    uv run python experiments/e054-activation-steering/prediction/judge.py \
        --prediction experiments/e054-activation-steering/results/prediction.json \
        --population experiments/e054-activation-steering/results/invitation_population.json \
        [--judged-arm vector|random_direction] \
        [--base-prediction FILE] [--source-texts FILE] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chain_model as m

BOOT = 10000
ARMS = {"vector": "vector", "random_direction": "random_direction", "no_vector": "no_vector"}
"""Conditions of ``invitation_population.json`` read for the three predicted arms."""


def paired(
    values: dict[str, float], questions: list[str], samples: list[list[str]]
) -> dict[str, Any]:
    """Return the mean over the questions and its 95% interval from resampling whole questions."""
    mean = sum(values[q] for q in questions) / len(questions)
    boot = [sum(values[q] for q in s) / len(s) for s in samples]
    return {
        "mean": mean,
        "ci95": m.interval(boot),
        "per_question": {q: values[q] for q in questions},
    }


def judge_difference(
    predicted: dict[str, Any], observed: dict[str, Any], base_observed: float, ratio: float | None
) -> dict[str, Any]:
    """Apply the rule fixed in advance to one paired difference."""
    lo, hi = predicted["interval90"]
    value = observed["mean"]
    inside = lo <= value <= hi
    sign = (value < 0) == (predicted["predicted"] < 0)
    errors = {
        "model": abs(predicted["predicted"] - value),
        "no change": abs(0.0 - value),
        "single agent reduction": (
            abs(base_observed * (ratio - 1.0) - value) if ratio is not None else None
        ),
    }
    not_better = [
        k for k, v in errors.items() if k != "model" and v is not None and errors["model"] >= v
    ]
    if not inside or not sign:
        verdict = "refuted"
    elif not_better:
        verdict = "confirmed, but the model does not err less than: " + ", ".join(not_better)
    else:
        verdict = "confirmed"
    return {
        "observed": value,
        "observed_ci95": observed["ci95"],
        "predicted": predicted["predicted"],
        "interval90": [lo, hi],
        "inside_interval": inside,
        "predicted_direction": sign,
        "references_with_observed_base": {
            "no change": 0.0,
            "single agent reduction": base_observed * (ratio - 1.0) if ratio is not None else None,
        },
        "errors": errors,
        "verdict": verdict,
        "not_discriminating_before_the_data": predicted["not_discriminating"],
        "references_inside_the_interval_before_the_data": predicted[
            "references_inside_the_interval"
        ],
    }


def judge_subset(
    block: dict[str, Any],
    finals: dict[str, dict[str, float]],
    questions: list[str],
    ratio: float | None,
    rng: random.Random,
) -> dict[str, Any]:
    """Judge every quantity on a set of questions."""
    samples = m.resamples(questions, BOOT, rng)
    vec = paired({q: finals[q]["vector"] for q in questions}, questions, samples)
    base = paired({q: finals[q]["no_vector"] for q in questions}, questions, samples)
    rnd = paired({q: finals[q]["random_direction"] for q in questions}, questions, samples)
    d_vec = paired(
        {q: finals[q]["vector"] - finals[q]["no_vector"] for q in questions}, questions, samples
    )
    d_rnd = paired(
        {q: finals[q]["random_direction"] - finals[q]["no_vector"] for q in questions},
        questions,
        samples,
    )
    d_spec = paired(
        {q: finals[q]["vector"] - finals[q]["random_direction"] for q in questions},
        questions,
        samples,
    )
    null = block["random_direction"]["interval90_between_two_equal_conditions"]
    level, level_base = block["level_with_vector"], block["level_without_vector"]
    return {
        "questions": questions,
        "main_difference_vector_minus_no_vector": judge_difference(
            block["difference"], d_vec, base["mean"], ratio
        ),
        "secondary_level_with_vector": {
            "observed": vec["mean"],
            "observed_ci95": vec["ci95"],
            "predicted": level["predicted"],
            "interval90": level["interval90"],
            "inside_interval": level["interval90"][0] <= vec["mean"] <= level["interval90"][1],
        },
        "secondary_level_without_vector": {
            "observed": base["mean"],
            "observed_ci95": base["ci95"],
            "predicted": level_base["predicted"],
            "interval90": level_base["interval90"],
            "inside_interval": level_base["interval90"][0]
            <= base["mean"]
            <= level_base["interval90"][1],
        },
        "random_direction_minus_no_vector": {
            "observed": d_rnd["mean"],
            "observed_ci95": d_rnd["ci95"],
            "predicted": 0.0,
            "observed_level": rnd["mean"],
            "verdict": "confirmed" if d_rnd["ci95"][0] <= 0.0 <= d_rnd["ci95"][1] else "refuted",
            "interval_width": d_rnd["ci95"][1] - d_rnd["ci95"][0],
            "interval90_between_two_equal_conditions": null,
            "inside_interval_between_two_equal_conditions": null[0] <= d_rnd["mean"] <= null[1],
        },
        "reported_vector_minus_random_direction": {
            "observed": d_spec["mean"],
            "observed_ci95": d_spec["ci95"],
        },
    }


def judge_base(
    closed: dict[str, Any], counts: dict[str, int], texts: dict[str, list[str]] | None
) -> dict[str, Any]:
    """Return which of B2 and T predicted the ten runs of the condition without a vector better.

    ``closed`` is the recorded closed prediction of that condition (recorded
    keys: ``domande`` questions, ``soglia_non_decolla`` the threshold of a run
    that does not take off, ``round``, ``catene`` chains with ``per_domanda``
    distributions, ``adozione_finale_media``, ``esecuzioni_con_al_piu_5_adottanti``
    and, for T, ``curve_per_regime``).

    Raises:
        ValueError: The questions differ from those of the closed prediction.
    """
    questions = list(closed["domande"])
    if sorted(counts) != sorted(questions):
        raise ValueError(
            "the questions of the condition differ from those of the closed prediction"
        )
    low = closed["soglia_non_decolla"]
    scores = {
        kind: {
            q: m.crps(closed["catene"][kind]["per_domanda"][q]["distribuzione"], counts[q])
            for q in questions
        }
        for kind in ("B2", "T")
    }
    samples = m.resamples(questions, BOOT, random.Random(m.SEED))
    diff = {q: scores["T"][q] - scores["B2"][q] for q in questions}
    boot = [sum(diff[q] for q in sample) / len(sample) for sample in samples]
    lo, hi = m.interval(boot)
    verdict = (
        "T predicted better"
        if hi < 0
        else "B2 predicted better"
        if lo > 0
        else "tie within the uncertainty: B2 stays"
    )
    observed_mean = sum(counts[q] for q in questions) / len(questions) / m.OTHERS
    observed_low = sum(counts[q] <= low for q in questions)
    out: dict[str, Any] = {
        "mean_crps": {kind: sum(v.values()) / len(v) for kind, v in scores.items()},
        "crps_per_question": scores,
        "difference_T_minus_B2": sum(diff.values()) / len(diff),
        "ci95": [lo, hi],
        "verdict": verdict,
        "mean_final_adoption_observed": observed_mean,
        "runs_with_at_most_5_adopters_observed": observed_low,
        "secondary_readings": {},
    }
    for kind in ("B2", "T"):
        e = closed["catene"][kind]
        a = e["adozione_finale_media"]
        out["secondary_readings"][kind] = {
            "mean_final_adoption_predicted": a["prevista"],
            "interval90": a["intervallo90"],
            "observed_inside_interval": a["intervallo90"][0]
            <= observed_mean
            <= a["intervallo90"][1],
            "runs_with_at_most_5_adopters_expected": e["esecuzioni_con_al_piu_5_adottanti"][
                "attese"
            ],
        }
    if texts is not None:
        curves = closed["catene"]["T"]["curve_per_regime"]
        rows, given = [], {}
        for q in questions:
            forms_list, last = [], "S"
            for text in texts[q]:
                last = m.source_form(text) if text else last
                forms_list.append(last)
            forms = "".join(forms_list)
            dist = m.chain_regimes(curves, forms, rounds=closed["round"])[-1]
            given[q] = m.crps(dist, counts[q])
            c = forms.count("C")
            group = (
                "always S"
                if c == 0
                else "C for one or two rounds"
                if c <= 2
                else "C for at least eight rounds"
                if c >= 8
                else "other"
            )
            rows.append(
                {
                    "question": q,
                    "forms": forms,
                    "rounds_with_form_C": c,
                    "final_adopters": counts[q],
                    "group": group,
                    "T_given_the_forms_adopters_expected": m.mean_fraction(dist) * m.OTHERS,
                }
            )
        groups: dict[str, list[int]] = {}
        for row in rows:
            groups.setdefault(row["group"], []).append(row["final_adopters"])
        out["source_text"] = {
            "per_question": rows,
            "final_adopters_by_group": {k: sorted(v) for k, v in groups.items()},
            "mean_crps_of_T_given_the_forms": sum(given.values()) / len(given),
            "note": "T given the forms uses the observed text: it is not a prediction.",
        }
    return out


def final_counts(
    population: dict[str, Any], questions: list[str]
) -> tuple[dict[str, dict[str, int]], int]:
    """Return the final adopters by question and arm, and the number of agents not instructed.

    Raises:
        ValueError: The questions differ from those of the prediction.
    """
    conditions = population["conditions"]
    counts = {
        q: {
            arm: int(conditions[cond]["questions"][q]["final_adopters"])
            for arm, cond in ARMS.items()
        }
        for q in conditions["no_vector"]["questions"]
    }
    if sorted(counts) != sorted(questions):
        raise ValueError("the questions of the outcomes differ from those of the prediction")
    agents = {
        int(conditions[c]["questions"][q]["agents_not_instructed"])
        for c in ARMS.values()
        for q in counts
    }
    if len(agents) != 1:
        raise ValueError("different numbers of agents that are not instructed")
    return counts, agents.pop()


def judge(
    forecast: dict[str, Any],
    population: dict[str, Any],
    base_prediction: dict[str, Any] | None = None,
    source_texts: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Return every verdict.

    Raises:
        ValueError: An impossible count.
    """
    main_block = forecast["main"]
    ratio = forecast["step1"]["single_agent"].get("ratio")
    questions = list(forecast["settings"]["step2_questions"])
    counts, agents = final_counts(population, questions)
    finals: dict[str, dict[str, float]] = {}
    for q in questions:
        finals[q] = {}
        for arm in ARMS:
            value = counts[q][arm]
            if not 0 <= value <= agents:
                raise ValueError("impossible count: " + q + " " + arm)
            finals[q][arm] = value / agents
    out: dict[str, Any] = {
        "prediction": {"chain": main_block["chain"], "rule": main_block["rule"]},
        "seed": m.SEED,
        "resamples": BOOT,
        "all_questions": judge_subset(main_block, finals, questions, ratio, random.Random(m.SEED)),
        "held_out": None,
    }
    held = main_block.get("held_out")
    if held is not None:
        out["held_out"] = judge_subset(
            held, finals, list(held["questions"]), ratio, random.Random(m.SEED)
        )
    out["no_vector_arm_B2_against_T"] = None
    if base_prediction is not None:
        out["no_vector_arm_B2_against_T"] = judge_base(
            base_prediction, {q: int(counts[q]["no_vector"]) for q in questions}, source_texts
        )
    return out


def judge_random_direction(forecast: dict[str, Any], population: dict[str, Any]) -> dict[str, Any]:
    """Return the main rule applied to the condition with the random direction.

    ``forecast`` is the prediction computed with the step-1 measures of the
    random direction, where the condition "with the vector" is the condition
    with the random direction. Nothing is estimated again: the observed
    condition with the random direction takes the place of the condition with
    the vector, and :func:`judge_subset` is called unchanged.

    Raises:
        ValueError: An impossible count.
    """
    main_block = forecast["main"]
    ratio = forecast["step1"]["single_agent"].get("ratio")
    questions = list(forecast["settings"]["step2_questions"])
    counts, agents = final_counts(population, questions)
    finals: dict[str, dict[str, float]] = {}
    for q in questions:
        for arm in ARMS:
            if not 0 <= counts[q][arm] <= agents:
                raise ValueError("impossible count: " + q + " " + arm)
        random_level = counts[q]["random_direction"] / agents
        finals[q] = {
            "vector": random_level,
            "random_direction": random_level,
            "no_vector": counts[q]["no_vector"] / agents,
        }
    blocks = {"all_questions": (main_block, questions)}
    held = main_block.get("held_out")
    if held is not None:
        blocks["held_out"] = (held, list(held["questions"]))
    out: dict[str, Any] = {
        "prediction": {
            "chain": main_block["chain"],
            "rule": main_block["rule"],
            "judged_arm": "random_direction",
        },
        "seed": m.SEED,
        "resamples": BOOT,
    }
    for key, (block, subset) in blocks.items():
        judged = judge_subset(block, finals, subset, ratio, random.Random(m.SEED))
        out[key] = {
            "questions": subset,
            "difference_random_direction_minus_no_vector": judged[
                "main_difference_vector_minus_no_vector"
            ],
            "level_with_random_direction": judged["secondary_level_with_vector"],
            "level_without_vector": judged["secondary_level_without_vector"],
        }
    return out


def main() -> None:
    """Read the prediction and the outcomes, write the verdicts."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--judged-arm", choices=("vector", "random_direction"), default="vector")
    parser.add_argument("--base-prediction", type=Path, default=None)
    parser.add_argument("--source-texts", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    forecast = json.loads(args.prediction.read_text(encoding="utf-8"))
    population = json.loads(args.population.read_text(encoding="utf-8"))
    base = (
        json.loads(args.base_prediction.read_text(encoding="utf-8"))
        if args.base_prediction is not None
        else None
    )
    texts = (
        json.loads(args.source_texts.read_text(encoding="utf-8"))["testi_della_fonte_braccio_base"]
        if args.source_texts is not None
        else None
    )
    result = (
        judge_random_direction(forecast, population)
        if args.judged_arm == "random_direction"
        else judge(forecast, population, base, texts)
    )
    text = json.dumps(result, indent=1, ensure_ascii=True) + "\n"
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "judgement.json").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
