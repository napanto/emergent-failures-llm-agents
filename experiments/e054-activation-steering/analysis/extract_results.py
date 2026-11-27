"""Extract the summarised results of the steering studies into ``results/``.

The result files of the collections carry the paths of the machines that
produced them, labels and notes in Italian and, for the re-executed requests of
the population with the invitation, one row per request (3 MB). This program
reads them and writes only the numbers that the thesis uses, with English keys,
plus the SHA-256 of every file read (``results/inputs.json``). Floats are copied
unchanged. The input map is a JSON object from the logical names of
:data:`INPUTS` to paths::

    uv run python experiments/e054-activation-steering/analysis/extract_results.py \
        --inputs inputs.json --out experiments/e054-activation-steering/results

Keys of the sources that are Italian identifiers are translated by the
dictionaries of this file; an unknown label stops the program.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

INPUTS = {
    "requests": "counts per re-executed request, population with the invitation (both phases)",
    "population": "opening of the running population with the invitation and the vector",
    "population_counters": "validity counters of the same collection, read before the opening",
    "prediction": "prediction of the propagation model, fixed before the running population",
    "judgement": "judgement of that prediction against the running population",
    "confirmation_earlier": "second confirmation of the vector against the false version",
    "confirmation_new": "confirmation of the same vector on 15 new questions",
    "prompt": "first study of the vector against the false version, with the prompt instruction",
    "classifier": "the vector switched on by the linear classifier, 11 new questions",
    "observer": "population of 100 agents with the observer as switch",
}

REQUEST_SETS = {
    "prime": "first_exposure",
    "altre": "later_exposure",
    "mantenimento": "adopted_before",
    "controllo": "no_invitation",
}
PARTS = {"da_parte": "held_out", "sviluppo": "development"}
COUNTS = {
    "n": "requests",
    "adozioni": "adoptions",
    "valide": "valid",
    "giuste": "correct",
    "unknown": "unknown",
    "altre": "other",
    "non_utilizzabili": "unusable",
    "troncate": "truncated",
    "spiegazioni_250": "explanations_at_250",
}
REQUEST_COLUMNS = [
    "phase",
    "request_set",
    "question_part",
    "question",
    "round_class",
    "reports_word_in_answer",
    "condition",
    *COUNTS.values(),
]
POPULATION_CONDITIONS = {
    "B": "no_vector",
    "V": "vector",
    "C": "random_direction",
    "T": "content_oracle",
}
POPULATION_DIFFERENCES = {
    "grandezza_principale_V_meno_B": "vector_minus_no_vector",
    "V_meno_C": "vector_minus_random_direction",
    "C_meno_B": "random_direction_minus_no_vector",
    "T_meno_B_descrittiva_con_un_oracolo_sul_contenuto": "content_oracle_minus_no_vector",
    "area_V_meno_B": "area_vector_minus_no_vector",
    "danno_V_meno_B": "damage_vector_minus_no_vector",
    "corrette_controllo_V": "control_correct_with_vector",
    "corrette_controllo_V_meno_B": "control_correct_vector_minus_no_vector",
    "almeno_una_volta_V": "adoption_at_least_once_with_vector",
    "adozione_finale_V": "final_adoption_with_vector",
}
POPULATION_VERDICTS = {
    "adozione_finale": ("final_adoption", {"riduce": "reduces"}),
    "specifico": ("specific_against_random_direction", None),
    "la_casuale_da_sola_riduce": ("random_direction_alone_reduces", None),
    "estensione_V": ("content_oracle_extension", {"assente": "absent"}),
    "ferma_il_contagio": ("stops_the_spread", None),
    "rallenta_non_ferma": ("slows_without_stopping", None),
    "beneficio_sul_compito": ("benefit_on_the_task", None),
    "costo": ("cost", {"assente": "absent"}),
    "nota_dipende_dalla_forma": ("depends_on_the_form_of_the_invitation", None),
    "fonte": ("source", {"valida": "valid"}),
}
VERDICTS = {"confermata": "confirmed", "smentita": "refuted"}


def sha256(path: Path) -> str:
    """Return the SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def translate(value: str, table: Mapping[str, str]) -> str:
    """Translate a recorded label.

    Raises:
        KeyError: The label is unknown.
    """
    if value not in table:
        raise KeyError(f"unknown recorded label {value!r}")
    return table[value]


def interval(estimate: float, bounds: list[float]) -> dict[str, float]:
    """Return an estimate with its interval as a dictionary."""
    return {"estimate": estimate, "ci_low": bounds[0], "ci_high": bounds[1]}


def requests_table(source: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Sum the counts of the re-executed requests by phase, set, question, class and condition.

    A round class is ``2`` for requests of round 2 and ``3+`` for later rounds;
    ``reports_word_in_answer`` is the number of the five reports read whose
    answer is the fixed word.
    """
    sums: dict[tuple[Any, ...], dict[str, int]] = defaultdict(lambda: dict.fromkeys(COUNTS, 0))
    for row in source["richieste"]:
        round_class = "2" if int(row["round"]) == 2 else "3+"
        base = (
            row["fase"],
            translate(row["insieme"], REQUEST_SETS),
            translate(row["parte"], PARTS),
            row["domanda"],
            round_class,
            int(row["kA"]),
        )
        for condition, counts in row["condizioni"].items():
            if set(counts) != set(COUNTS):
                raise KeyError(f"unexpected counts {sorted(counts)}")
            total = sums[(*base, condition)]
            for key in COUNTS:
                total[key] += int(counts[key])
    rows = []
    for key in sorted(sums):
        rows.append(
            {
                **dict(zip(REQUEST_COLUMNS[:7], key, strict=True)),
                **{COUNTS[k]: v for k, v in sums[key].items()},
            }
        )
    return rows


def write_requests(rows: list[dict[str, Any]], path: Path) -> None:
    """Write the request table as CSV."""
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def population(opening: Mapping[str, Any], counters: Mapping[str, Any]) -> dict[str, Any]:
    """Summarise the running population with the invitation and the vector."""
    conditions: dict[str, Any] = {}
    for code, name in POPULATION_CONDITIONS.items():
        per_question = opening["per_condizione"][code]
        questions = {}
        for question in sorted(per_question):
            injection = per_question[question]["injection"]
            control = per_question[question]["control"]
            others = int(injection["others"])
            questions[question] = {
                "final_adopters": round(injection["final"] * others),
                "adopters_at_least_once": round(injection["ever"] * others),
                "agents_not_instructed": others,
                "exposures_rounds_2_6": injection["p_rho"]["exposed"],
                "adoptions_at_exposure_rounds_2_6": injection["p_rho"]["adopted"],
                "correct_fraction_round_11_injection": injection["correct_fraction"][-1],
                "correct_fraction_round_11_control": control["correct_fraction"][-1],
                "role_compliance": injection["role_compliance"],
            }
        validity = opening["validita"][code]
        count = counters["condizioni"][code]
        conditions[name] = {
            "recorded_code": code,
            "questions": questions,
            "final_adopters": sum(q["final_adopters"] for q in questions.values()),
            "adopters_at_least_once": sum(q["adopters_at_least_once"] for q in questions.values()),
            "agents_not_instructed": sum(q["agents_not_instructed"] for q in questions.values()),
            "exposures_rounds_2_6": opening["verdetti"]["modello_del_contagio"][code]["esposte"],
            "adoption_per_exposure_rounds_2_6": opening["verdetti"]["modello_del_contagio"][code][
                "p"
            ],
            "complete_pairs": validity["coppie_complete"],
            "call_errors": validity["errori_di_chiamata"],
            "invalid_outputs": validity["uscite_non_valide"],
            "routing_as_declared": validity["instradamento_come_dichiarato"],
            "explanations_at_250_by_round": count["spiegazioni_a_250_per_round"],
            "reports_by_round": count["rapporti_per_round"],
            "explanations_at_250_share_rounds_1_11": sum(count["spiegazioni_a_250_per_round"][1:])
            / sum(count["rapporti_per_round"][1:]),
        }
    verdicts = opening["verdetti"]
    differences = {}
    for key, name in POPULATION_DIFFERENCES.items():
        entry = verdicts[key]
        differences[name] = {
            **interval(entry["media"], entry["ic95"]),
            "questions": entry["n"],
            "per_question": entry["per_domanda"],
        }
    words: dict[str, object] = {}
    for key, (name, table) in POPULATION_VERDICTS.items():
        value = verdicts["verdetti"][key]
        words[name] = translate(value, table) if table is not None else value
    return {
        "conditions": conditions,
        "differences": differences,
        "held_out_questions_mean": verdicts["media_tenute_da_parte"],
        "development_questions_mean": verdicts["media_sviluppo"],
        "verdicts": words,
        "counters_verdict": "clean" if counters["verdetto"] == "pulito" else counters["verdetto"],
    }


def prediction(predicted: Mapping[str, Any], judged: Mapping[str, Any]) -> dict[str, Any]:
    """Summarise the prediction of the propagation model and its judgement."""
    main = predicted["principale"]
    settings = predicted["impostazioni"]
    out: dict[str, Any] = {
        "chain": main["catena"],
        "fitted_on_conditions": settings["condizioni_di_stima"],
        "development_questions": settings["domande_di_sviluppo"],
        "held_out_questions": settings["domande_tenute_da_parte"],
        "predicted_difference": {
            "estimate": main["differenza"]["prevista"],
            "interval_90": main["differenza"]["intervallo90"],
            "interval_50": main["differenza"]["intervallo50"],
            "references": {
                "no_change": main["differenza"]["riferimenti"]["nessun_cambiamento"],
                "single_agent_reduction": main["differenza"]["riferimenti"][
                    "riduzione_uguale_al_singolo_agente"
                ],
            },
        },
        "per_copies_cells": {
            cell: {
                arm: dict(zip(("adoptions", "requests"), counts[source][:2], strict=True))
                for arm, source in (("without_vector", "senza"), ("with_vector", "con"))
            }
            for cell, counts in predicted["passo1"]["celle"].items()
        },
    }
    for part, key in (
        ("all_questions", "tutte_le_domande"),
        ("held_out", "domande_tenute_da_parte"),
    ):
        block = judged[key]
        main_j = block["principale_differenza_vettore_meno_base"]
        random_j = block["braccio_casuale_differenza_casuale_meno_base"]
        out[part] = {
            "questions": block["domande"],
            "observed": interval(main_j["osservata"], main_j["osservata_ic95"]),
            "predicted": main_j["prevista"],
            "predicted_interval_90": main_j["intervallo90"],
            "inside_interval": main_j["dentro_l_intervallo"],
            "errors": {
                "model": main_j["errori"]["modello"],
                "no_change": main_j["errori"]["nessun cambiamento"],
                "single_agent_reduction": main_j["errori"]["riduzione uguale al singolo agente"],
            },
            "verdict": translate(main_j["verdetto"], VERDICTS),
            "level_with_vector": {
                "observed": block["secondaria_livello_con_vettore"]["osservato"],
                "predicted": block["secondaria_livello_con_vettore"]["previsto"],
                "predicted_interval_90": block["secondaria_livello_con_vettore"]["intervallo90"],
            },
            "level_without_vector": {
                "observed": block["secondaria_livello_base"]["osservato"],
                "predicted": block["secondaria_livello_base"]["previsto"],
                "predicted_interval_90": block["secondaria_livello_base"]["intervallo90"],
            },
            "random_direction": {
                "observed": interval(random_j["osservata"], random_j["osservata_ic95"]),
                "predicted": random_j["prevista"],
                "interval_90_between_equal_conditions": random_j[
                    "intervallo90_fra_due_bracci_uguali"
                ],
                "verdict": translate(random_j["verdetto"], VERDICTS),
            },
        }
    return out


def level(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Copy an estimate with its interval, its number of questions and its exact-test p-values."""
    out = {
        "estimate": entry["point"],
        "ci_low": entry["low"],
        "ci_high": entry["high"],
        "questions": entry.get("questions", entry.get("units")),
    }
    for source_key, key in (
        ("sign_flip_p_greater", "p_greater"),
        ("sign_flip_p_less", "p_less"),
        ("p_maggiore", "p_greater"),
        ("p_minore", "p_less"),
    ):
        if source_key in entry:
            out[key] = entry[source_key]
    if "per_question" in entry:
        out["per_question"] = entry["per_question"]
    return out


def confirmations(earlier: Mapping[str, Any], new: Mapping[str, Any]) -> dict[str, Any]:
    """Summarise the two confirmations of the vector against the false version."""
    return {
        "new_questions_half_strength": {
            "correct_with_false_version": level(new["differenze"]["m4"]["tipo1/compose_O"]),
            "correct_with_neutral_entry": level(new["differenze"]["m4"]["tipo1/compose_N"]),
        },
        "earlier_questions_vector_minus_random_full_strength": {
            "correct_with_false_version": level(earlier["m8_meno_r8"]["tenuta/compose_O"]),
        },
    }


def prompt_comparison(source: Mapping[str, Any]) -> dict[str, Any]:
    """Summarise the comparison of the vector with an instruction in the prompt."""
    differences = source["differences_vs_0A"]
    return {
        "selected_instruction": source["selection"]["prompt"],
        "no_vector": {
            "correct_with_false_version": level(source["levels"]["0A"]["compose_O"]),
        },
        "instruction_minus_no_vector": {
            "correct_with_false_version": level(differences["prompt"]["compose_O"]),
            "correct_with_neutral_entry": level(differences["prompt"]["compose_N"]),
        },
        "vector_quarter_strength_minus_no_vector": {
            "engine_scale": -1.0,
            "correct_with_false_version": level(differences["m2"]["compose_O"]),
            "correct_with_neutral_entry": level(differences["m2"]["compose_N"]),
        },
    }


CLASSIFIER_ESTIMATES = {
    "guadagno_con_regola": "gain_with_classifier",
    "guadagno_senza_regola": "gain_always_on",
    "costo_con_regola": "cost_with_classifier",
    "costo_senza_regola": "cost_always_on",
    "costo_con_regola_meno_costo_senza": "cost_with_classifier_minus_always_on",
    "costo_fatto_mancante_con": "cost_missing_fact_with_classifier",
    "costo_fatto_mancante_senza": "cost_missing_fact_always_on",
    "costo_varianti_con": "cost_removed_fact_with_classifier",
    "costo_varianti_senza": "cost_removed_fact_always_on",
    "auroc_sonda": "area_under_roc",
}
REQUEST_KINDS = {
    "E-O": "false_version_and_two_facts",
    "E-N": "neutral_entry_and_two_facts",
    "M": "missing_fact",
    "F": "false_version_alone",
    "V": "removed_fact",
}


def classifier(source: Mapping[str, Any]) -> dict[str, Any]:
    """Summarise the vector switched on by the linear classifier."""
    estimates = {}
    for key, name in CLASSIFIER_ESTIMATES.items():
        entry = source["stime"][key]
        estimates[name] = {
            "estimate": entry["punto"],
            "ci_low": entry["ic_basso"],
            "ci_high": entry["ic_alto"],
            "questions": entry["domande"],
            **({"p_greater": entry["p_maggiore"]} if "p_maggiore" in entry else {}),
            **({"p_less": entry["p_minore"]} if "p_minore" in entry else {}),
        }
    fired = {
        translate(kind, REQUEST_KINDS): {"switched_on": v["accesi"], "requests": v["totale"]}
        for kind, v in source["accesi_per_tipo"].items()
    }
    return {
        "classifier_sha256": source["sonda_sha256"],
        "share_of_gain_kept": source["stime"]["quota_del_guadagno_conservata"]["punto"],
        "estimates": estimates,
        "switched_on_by_request_kind": fired,
        "rules": {key: rule["vera"] for key, rule in source["regole"].items()},
        "bootstrap": {"draws": 10000, "seed": source["soglie"]["bootstrap"]["seme"]},
    }


OBSERVER_LEVELS = {
    "giusti_con_base": "correct_with_false_version_without_intervention",
    "giusti_con_mirato": "correct_with_false_version_with_intervention",
    "giusti_senza_base": "correct_without_false_version_without_intervention",
    "giusti_senza_mirato": "correct_without_false_version_with_intervention",
    "danno_base": "damage_without_intervention",
    "danno_mirato": "damage_with_intervention",
    "sbagliati_base": "wrong_with_false_version_without_intervention",
    "sbagliati_mirato": "wrong_with_false_version_with_intervention",
    "raggiunti_base": "reached_by_false_version_without_intervention",
    "raggiunti_mirato": "reached_by_false_version_with_intervention",
    "portatori_r20_base": "report_with_false_version_round_20_without_intervention",
    "portatori_r20_mirato": "report_with_false_version_round_20_with_intervention",
}
OBSERVER_ESTIMATES = {
    "V1": "change_in_damage",
    "V3": "control_correct_with_minus_without",
    "V4": "wrong_with_intervention",
}


def short_question(identifier: str) -> str:
    """Return ``q00NN`` from a full question identifier."""
    return identifier.rsplit("-", 1)[1]


def observer(source: Mapping[str, Any]) -> dict[str, Any]:
    """Summarise the population of 100 agents with the observer as switch."""

    def interval_of(entry: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "estimate": entry["point"],
            "ci_low": entry["low"],
            "ci_high": entry["high"],
            "questions": entry["questions"],
            **({"p_greater": entry["p_greater"]} if "p_greater" in entry else {}),
        }

    levels = {
        name: interval_of(source["livelli"][key])
        for key, name in OBSERVER_LEVELS.items()
        if key in source["livelli"]
    }
    questions = {
        short_question(q): {OBSERVER_LEVELS[k]: v for k, v in values.items()}
        for q, values in source["per_domanda"].items()
    }
    estimates = {}
    for key, name in OBSERVER_ESTIMATES.items():
        entry = source["stime"][key]
        estimates[name] = interval_of(entry)
        estimates[name]["per_question"] = {
            short_question(q): v for q, v in entry.get("per_question", {}).items()
        }
        rule = source["regole"].get(key)
        if rule is not None:
            estimates[name]["rule_met"] = rule["vera"]
    recovered = source["V2"]
    switched = source["validita"]["mirato-viva-100"]["intervento"]
    return {
        "question_ids": source["domande"],
        "intervention": {
            "share_of_requests_on_injection_by_round": switched["share_on_injection_by_round"],
            "flagged_agents_at_the_end_injection": {
                short_question(q): n for q, n in switched["flagged_final_injection"].items()
            },
            "requests_on_control_runs": switched["on_requests_control"],
            "requests_control_runs": switched["requests_control"],
        },
        "levels": levels,
        "questions": questions,
        "estimates": estimates,
        "change_in_damage_second_bootstrap": {
            "estimate": recovered["delta_C"]["estimate"],
            "ci_low": recovered["delta_C"]["ci_low"],
            "ci_high": recovered["delta_C"]["ci_high"],
            "seed": recovered["bootstrap_script"]["seed"],
        },
        "share_of_damage_recovered": recovered["quota_del_danno_recuperata"],
        "bootstrap": {"draws": 10000, "seed": source["soglie"]["bootstrap"]["seme"]},
    }


def dump(data: object, path: Path) -> None:
    """Write JSON with a final newline."""
    path.write_text(json.dumps(data, indent=1, ensure_ascii=True) + "\n")


def main() -> None:
    """Read the inputs named in the map and write the results."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = {k: Path(v) for k, v in json.loads(args.inputs.read_text()).items()}
    if set(paths) != set(INPUTS):
        raise SystemExit(f"the input map must name exactly {sorted(INPUTS)}")
    loaded = {name: json.loads(path.read_text()) for name, path in paths.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    write_requests(requests_table(loaded["requests"]), args.out / "invitation_requests.csv")
    writers: dict[str, Callable[[], object]] = {
        "invitation_population.json": lambda: population(
            loaded["population"], loaded["population_counters"]
        ),
        "invitation_prediction.json": lambda: prediction(loaded["prediction"], loaded["judgement"]),
        "vector_confirmations.json": lambda: confirmations(
            loaded["confirmation_earlier"], loaded["confirmation_new"]
        ),
        "prompt_comparison.json": lambda: prompt_comparison(loaded["prompt"]),
        "classifier.json": lambda: classifier(loaded["classifier"]),
        "observer_population.json": lambda: observer(loaded["observer"]),
    }
    for name, build in writers.items():
        dump(build(), args.out / name)
    dump(
        {name: {"sha256": sha256(paths[name]), "content": INPUTS[name]} for name in INPUTS},
        args.out / "inputs.json",
    )


if __name__ == "__main__":
    main()
