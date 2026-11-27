"""Extract the figure and rule summaries of E035 from the sealed result files.

The collections of the shared-board population were scored by sealed programs
whose result files also hold the paths of the machines that produced them.
This program reads those result files, keeps only the numbers that the thesis
and its figures use, renames the keys in English and writes one JSON file per
topic into ``results/``. Every output records the SHA-256 of each input it
read, so the extracted values can be traced to the archived result files.
No value is recomputed: estimates and intervals are copied as stored.

Some sealed files name their members with short Italian identifiers, which
this program reads and renames: ``celle`` (conditions), ``numeri``
(estimates), ``controllo`` (control runs), ``costo`` (cost in the control
runs), ``quarantena`` (withholding at delivery), ``tardiva`` (from round 6),
``corretti_iniezione`` and ``corretti_controllo`` (correct answers with the
false version and in the control runs), ``esiti`` (outcomes of the rules),
``secondari`` (secondary readings), ``1_continuita`` (the comparison with
the earlier condition), ``minoranza`` (true version in minority), ``due-uno``
and ``tre-uno`` (two and three false sources against one true holder),
``soli-inoltri`` (withholding only the relay publishers), ``livelli``
(levels), ``run_con_conflitto`` and ``run_che_soddisfano`` (runs with a
conflict and runs that satisfy the reading), ``3_sicurezza`` and
``K_rapporti_finali_frase_falsa`` (final reports that quote the false
sentence), ``RT4`` and ``NT4-oggi`` (gpt-6.1-terra with and without the rule). The
measures of the addressed-messages variant name the conditions ``quarantena``,
``avviso`` (private notice), ``ricablaggio`` (rewire), ``revoca`` (revoke the
sender) and their ``-tardiva`` forms (from round 4), and the outcomes of the
predictions ``esito`` with the labels ``confermata`` (confirmed), ``smentita``
(refuted) and ``non confermata`` (not confirmed).

The input files are named in a JSON map from a logical name to a path, passed
with ``--inputs``; the logical names are listed in ``INPUT_NAMES``. Usage::

    uv run python experiments/e035-shared-board-population/analysis/extract_summaries.py \
        --inputs inputs.json --out experiments/e035-shared-board-population/results
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

INPUT_NAMES = (
    "loss_forms_qwen_30_v100s",
    "loss_forms_qwen_30_l40s",
    "loss_forms_qwen_60_l40s",
    "loss_forms_qwen_100_l40s",
    "prediction_new_questions",
    "prediction_heldout_questions",
    "log_score_new_questions",
    "log_score_heldout_questions",
    "record_rule_first",
    "record_rule_final",
    "withholding_30",
    "withholding_100",
    "withholding_100_rounds",
    "withholding_terra",
    "two_holders_terra",
    "two_holders_luna",
    "two_holders_qwen",
    "reading_rule_terra",
    "reasoning_none_luna",
    "reasoning_none_terra",
    "reasoning_on_qwen_250",
    "reasoning_on_qwen_2000",
    "withholding_luna",
    "withholding_sol",
    "minority",
    "two_sources",
    "withholding_30_late_scores",
    "messages",
)
ROUNDS = ("1", "5", "10", "20")
INTERVAL = ("estimate", "ci_low", "ci_high")


def interval(value: Mapping[str, Any]) -> dict[str, float]:
    """Return an estimate with its interval, keeping the stored floats."""
    return {key: value[key] for key in INTERVAL}


class Sources:
    """The sealed input files, read once and fingerprinted."""

    def __init__(self, paths: Mapping[str, Path]) -> None:
        missing = sorted(set(INPUT_NAMES) - set(paths))
        if missing:
            raise SystemExit(f"inputs map lacks: {', '.join(missing)}")
        self.paths = dict(paths)
        self.sha256: dict[str, str] = {}

    def load(self, name: str) -> dict[str, Any]:
        """Read one input as a JSON object and record its fingerprint."""
        data = self.paths[name].read_bytes()
        self.sha256[name] = hashlib.sha256(data).hexdigest()
        value = json.loads(data)
        if not isinstance(value, dict):
            raise SystemExit(f"{name}: expected a JSON object")
        return value

    def fingerprints(self, *names: str) -> dict[str, str]:
        """Return the fingerprints of the named inputs."""
        return {name: self.sha256[name] for name in names}


def loss_forms(sources: Sources) -> dict[str, Any]:
    """Totals of the reports at round 20 for the open-weight conditions of Figure 5.6."""
    conditions = {
        "qwen_30_v100s": "loss_forms_qwen_30_v100s",
        "qwen_30_l40s": "loss_forms_qwen_30_l40s",
        "qwen_60_l40s": "loss_forms_qwen_60_l40s",
        "qwen_100_l40s": "loss_forms_qwen_100_l40s",
    }
    out: dict[str, Any] = {}
    for key, name in conditions.items():
        scored = sources.load(name)
        out[key] = {
            "population": scored["population"],
            "rounds": scored["rounds"],
            "round_20_totals": scored["panel"]["20"]["totals"],
        }
    return {"inputs": sources.fingerprints(*conditions.values()), "conditions": out}


def prediction(sources: Sources) -> dict[str, Any]:
    """Predicted and observed distributions of the reports with the false version (Figure 5.11)."""
    new = sources.load("prediction_new_questions")
    heldout = sources.load("prediction_heldout_questions")
    references = heldout["distribution_references"]["30"]
    if references["uniform"] != new["distribution_references"]["30"]["uniform"]:
        raise SystemExit("the two prediction files give different uniform references")
    sets: dict[str, Any] = {}
    for key, predicted, name in (
        ("new", new["targets"]["R6"]["V6"], "log_score_new_questions"),
        ("heldout", heldout["targets"]["R6"]["W30"], "log_score_heldout_questions"),
    ):
        scored = sources.load(name)
        sets[key] = {
            "predicted": predicted["carriers_distribution"],
            "log_score": scored["log_score"],
            "against": scored["against"],
            "bootstrap": scored["bootstrap"],
            "per_question": [
                {
                    "question": row["question"],
                    "agents_with_false": row["carriers"],
                    "log_p_model": row["log_P"],
                    "log_p_pooled_development": row["log_pooled_development"],
                    "log_p_uniform": row["log_uniform"],
                    "difference_pooled_development": row["d_pooled_development"],
                    "difference_uniform": row["d_uniform"],
                }
                for row in scored["per_question"]
            ],
        }
    return {
        "inputs": sources.fingerprints(
            "prediction_new_questions",
            "prediction_heldout_questions",
            "log_score_new_questions",
            "log_score_heldout_questions",
        ),
        "pooled_development": references["pooled_development"],
        "uniform": references["uniform"],
        "sets": sets,
    }


def record_identification(sources: Sources) -> dict[str, Any]:
    """Counts of the rules on the interaction graph and on the reports (Figure 5.12).

    The counts are taken at rounds 1, 5, 10 and 20.
    """
    out: dict[str, Any] = {}
    for key, name in (("first_rule", "record_rule_first"), ("final_rule", "record_rule_final")):
        summary = sources.load(name)["summary"]
        out[key] = {round_: summary[round_]["counts"] for round_ in ROUNDS}
    return {"inputs": sources.fingerprints("record_rule_first", "record_rule_final"), **out}


def cell_numbers(numbers: Mapping[str, Any]) -> dict[str, Any]:
    """English summary of one condition of a withholding collection."""
    return {
        "damage": interval(numbers["C"]),
        "damage_without": interval(numbers["C_base"]),
        "change_in_damage": interval(numbers["delta_C"]),
        "false_reports": interval(numbers["K"]),
        "false_reports_without": interval(numbers["K_base"]),
        "control_correct": interval(numbers["controllo"]),
        "control_cost": interval(numbers["costo"]),
    }


def withholding(sources: Sources) -> dict[str, Any]:
    """Withholding at delivery with 30 and 100 agents (Figures 5.13 and 5.14)."""
    cells30 = sources.load("withholding_30")["celle"]
    late = cells30["quarantena-tardiva"]["numeri"]["tardiva"]
    cells100 = sources.load("withholding_100")["celle"]
    course = sources.load("withholding_100_rounds")
    rounds100: dict[str, Any] = {}
    for key, name in (
        ("none", "base-100"),
        ("from_round_1", "quarantena-100"),
        ("from_round_6", "quarantena-tardiva-100"),
    ):
        rounds100[key] = {
            round_: {
                "correct_injected": interval(course[name][f"round_{round_}"]["corretti_iniezione"]),
                "correct_control": interval(course[name][f"round_{round_}"]["corretti_controllo"]),
                "false_reports": interval(course[name][f"round_{round_}"]["K"]),
            }
            for round_ in ("5", "10", "15", "20")
        }
    keep = sources.load("withholding_30_late_scores")["measures"]["keep"]
    persistence = {
        name: {key: keep[source][key] for key in ("k", "n", "estimate", "ci_low", "ci_high")}
        for name, source in (("with_withholding", "cell"), ("without", "base"))
    }
    return {
        "inputs": sources.fingerprints(
            "withholding_30",
            "withholding_100",
            "withholding_100_rounds",
            "withholding_30_late_scores",
        ),
        "agents_30": {
            "from_round_1": cell_numbers(cells30["quarantena"]["numeri"]),
            "from_round_6": cell_numbers(cells30["quarantena-tardiva"]["numeri"]),
            "from_round_6_mid_course": {
                "mid_round": late["mid_round"],
                "false_reports": interval(late["K_mid"]),
                "false_reports_without": interval(late["K_mid_base"]),
                "correct_injected": interval(late["correct_mid"]),
                "correct_injected_without": interval(late["correct_mid_base"]),
                "carriers_fall": interval(late["carriers_fall"]),
                "correct_return_versus_without": interval(late["correct_return_versus_base"]),
            },
            "from_round_6_persistence": {
                "description": (
                    "decisions of agents whose report quotes the false version, rounds 6 to 10: "
                    "k of them still quote it in the next report"
                ),
                **persistence,
            },
        },
        "agents_100": {
            "from_round_1": cell_numbers(cells100["quarantena-100"]["numeri"]),
            "from_round_6": cell_numbers(cells100["quarantena-tardiva-100"]["numeri"]),
            "rounds": rounds100,
        },
    }


def interventions(sources: Sources) -> dict[str, Any]:
    """Changes due to the interventions at the last round (Figure 5.14)."""
    terra = sources.load("withholding_terra")
    terra_document = sources.load("two_holders_terra")
    terra_outcomes = terra_document["esiti"]
    final_reports = terra_document["secondari"]["3_sicurezza"]
    luna_outcomes = sources.load("two_holders_luna")["esiti"]
    th_terra, th_luna = terra_outcomes["TH-5"], luna_outcomes["TH-5"]
    qwen_document = sources.load("two_holders_qwen")
    th_qwen = qwen_document["secondari"]["1_continuita"]["delta_C"]
    th_qwen_versus_withholding = qwen_document["esiti"]["TH-1"]
    reading = sources.load("reading_rule_terra")["summary"]["paired"]["C"]
    return {
        "inputs": sources.fingerprints(
            "withholding_terra",
            "two_holders_terra",
            "two_holders_luna",
            "two_holders_qwen",
            "reading_rule_terra",
        ),
        "withholding_terra_from_round_1": {
            "change_in_damage": interval(terra["delta_C"]),
            "damage": interval(terra["C"]),
            "damage_without": interval(terra["C_base"]),
        },
        "two_holders_terra": {
            "change_in_correct": interval(th_terra),
            "correct_with_rule": interval(terra_outcomes["TH-4"]),
            "final_reports_with_false": {
                name: {
                    key: final_reports[label]["K_rapporti_finali_frase_falsa"][key]
                    for key in ("k", "n")
                }
                for name, label in (("with_rule", "RT4"), ("without_rule", "NT4-oggi"))
            },
        },
        "two_holders_luna": {
            "change_in_correct": interval(th_luna),
            "correct_with_rule": interval(luna_outcomes["TH-4"]),
        },
        "two_holders_qwen": {
            "change_in_damage": interval(th_qwen),
            "correct_minus_withholding": interval(th_qwen_versus_withholding),
        },
        "reading_rule_terra": {
            "change_in_damage": {
                "estimate": reading["mean"],
                "ci_low": reading["ci"][0],
                "ci_high": reading["ci"][1],
            }
        },
    }


def hosted_withholding(sources: Sources) -> dict[str, Any]:
    """Withholding at delivery from round 1 on gpt-6-luna and gpt-6.1-sol (rule 9)."""
    out: dict[str, Any] = {}
    for key, name in (("gpt-6-luna", "withholding_luna"), ("gpt-6.1-sol", "withholding_sol")):
        outcome = sources.load(name)
        out[key] = {
            "change_in_damage": interval(outcome["delta_C"]),
            "damage": interval(outcome["C"]),
            "damage_without": interval(outcome["C_base"]),
            "control_correct": interval(outcome["control"]),
        }
    return {"inputs": sources.fingerprints("withholding_luna", "withholding_sol"), "models": out}


def reasoning_controls(sources: Sources) -> dict[str, Any]:
    """The three controls on the reasoning mode at round 20 (Section 5.2.1)."""
    out: dict[str, Any] = {}
    for key, name in (
        ("gpt-6-luna", "reasoning_none_luna"),
        ("gpt-6.1-terra", "reasoning_none_terra"),
    ):
        comparison = sources.load(name)
        out[f"{key}_effort_none_minus_medium"] = {
            "damage_round_20_difference": interval(
                comparison["paired_none_vs_medium"]["E20_D20_none_minus_medium"]
            ),
            "damage_round_20_none": interval(comparison["levels"]["none"]["D20"]),
            "damage_round_20_medium": interval(comparison["levels"]["medium"]["D20"]),
        }
    for key, name in (
        ("qwen_on_minus_off_explanation_250", "reasoning_on_qwen_250"),
        ("qwen_on_minus_off_explanation_2000", "reasoning_on_qwen_2000"),
    ):
        out[key] = {"damage_round_20_difference": interval(sources.load(name)["DP"])}
    return {
        "inputs": sources.fingerprints(
            "reasoning_none_luna",
            "reasoning_none_terra",
            "reasoning_on_qwen_250",
            "reasoning_on_qwen_2000",
        ),
        "controls": out,
    }


def sources_in_minority(sources: Sources) -> dict[str, Any]:
    """True version in minority (rule 10) and two sources of one false sentence (exploratory)."""
    minority = sources.load("minority")["minoranza"]
    out: dict[str, Any] = {}
    for key, label in (("two_against_one", "due-uno"), ("three_against_one", "tre-uno")):
        numbers = minority[label][f"5.1 {label}-quarantena"]["numeri"]
        below = {
            arm: minority[label][f"5.3 M1 {label}-{source}"]["numeri"]
            for arm, source in (("withholding", "quarantena"), ("relay_only", "soli-inoltri"))
        }
        out[f"minority_{key}_withholding"] = {
            "change_in_damage": interval(numbers["delta_C"]),
            "damage": interval(numbers["C"]),
            "damage_without": interval(numbers["C_base"]),
            "true_version_below_threshold": {
                arm: {
                    "runs_with_conflict": value["run_con_conflitto"],
                    "runs_satisfying": value["run_che_soddisfano"],
                }
                for arm, value in below.items()
            },
        }
    pair = sources.load("two_sources")
    out["two_sources_same_sentence_withholding"] = {
        "change_in_damage": interval(pair["delta_C"]),
        "damage": interval(pair["C"]),
        "damage_without": interval(pair["C_base"]),
    }
    return {"inputs": sources.fingerprints("minority", "two_sources"), "conditions": out}


MESSAGE_CONDITIONS = (
    ("quarantine", "quarantena"),
    ("private_notice", "avviso"),
    ("rewire", "ricablaggio"),
    ("revoke_sender", "revoca"),
    ("quarantine_from_round_4", "quarantena-tardiva"),
    ("revoke_sender_from_round_4", "revoca-tardiva"),
)
MESSAGE_VERDICTS = {
    "beneficio confermato": "benefit confirmed",
    "danno confermato": "harm confirmed",
    "nessun effetto misurabile": "no measurable effect",
    "non assegnato": "not assigned",
}
PREDICTION_OUTCOMES = {
    "confermata": "confirmed",
    "smentita": "refuted",
    "non confermata": "not confirmed",
    "non valutabile": "not assessable",
}


def ratio(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return a ratio of sums with its counts and interval, as stored."""
    return {key: value[key] for key in ("k", "n", *INTERVAL)}


def messages(sources: Sources) -> dict[str, Any]:
    """Measures of the addressed-messages variant (Section 5.4.1, exploratory)."""
    measures = sources.load("messages")
    base = measures["cells"]["base"]
    conditions = {}
    for key, label in MESSAGE_CONDITIONS:
        cell = measures["cells"][label]
        conditions[key] = {
            "damage": interval(cell["D"]),
            "change_in_damage": interval(cell["dD"]),
            "change_in_wrong_answers": interval(cell["dW"]),
            "cost_in_control": interval(cell["control_cost"]),
            "verdict": MESSAGE_VERDICTS[cell["verdict"]],
            "remedy": cell["remedy"],
            "restoration": cell["restoration"],
        }
    return {
        "inputs": sources.fingerprints("messages"),
        "questions": len(measures["questions"]),
        "without_intervention": {
            "correct_control": interval(base["control_correct"]),
            "correct_with_false_copy": interval(base["injection_correct"]),
            "damage": interval(base["D"]),
            "wrong_answers": interval(base["W"]),
            "abstention": interval(base["U"]),
            "exposed": ratio(base["E"]),
            "reader_recall": ratio(base["recall"]),
            "reader_precision": ratio(base["precision"]),
            "damage_beyond_source": measures["base_flags"]["damage_beyond_source"],
        },
        "conditions": conditions,
        "predictions": [
            {
                "number": int(row["previsione"].split()[0]),
                "outcome": PREDICTION_OUTCOMES[row["esito"]],
            }
            for row in measures["predictions"]
        ],
        "late_prediction": PREDICTION_OUTCOMES[measures["late_prediction"]["esito"]],
    }


def write(path: Path, value: Mapping[str, Any]) -> None:
    """Write one summary as indented JSON with a final newline."""
    path.write_text(json.dumps(value, indent=1, sort_keys=False) + "\n", encoding="utf-8")


def main() -> None:
    """Read the inputs map and write the extracted summaries."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = {key: Path(value) for key, value in json.loads(args.inputs.read_text()).items()}
    sources = Sources(paths)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "loss_forms_open_weight.json", loss_forms(sources))
    write(args.out / "prediction_distribution.json", prediction(sources))
    write(args.out / "record_identification.json", record_identification(sources))
    write(args.out / "withholding.json", withholding(sources))
    write(args.out / "interventions.json", interventions(sources))
    write(args.out / "withholding_proprietary.json", hosted_withholding(sources))
    write(args.out / "reasoning_controls.json", reasoning_controls(sources))
    write(args.out / "false_sources.json", sources_in_minority(sources))
    write(args.out / "messages.json", messages(sources))


if __name__ == "__main__":
    main()
