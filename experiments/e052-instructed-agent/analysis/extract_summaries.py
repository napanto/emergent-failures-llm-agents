"""Extract the summaries of E052 from the sealed result files of its collections.

Every collection of this experiment was analysed once by a sealed opening
program, whose result file also holds the paths of the machine that produced
it and labels in Italian. This program reads those result files, keeps the
numbers that the thesis, its figures and the rules use, renames the keys in
English and writes three JSON files into ``results/``. Every output records
the SHA-256 of each input it read. No estimate or interval is recomputed:
values are copied as stored.

The sealed files name their members with short Italian identifiers, which
this program reads and renames: ``celle`` and ``cella`` (conditions),
``regola_D`` and the rules ``D4``, ``D5``, ``D11``, ``D12`` (adoption of the
invitation), ``H4``, ``H5``, ``regola_H`` (damage at round 11), ``A1``-``A3``
and ``B1``-``B3`` (damage and implied answers of the three kinds that defend a
false version), ``C2``, ``C3``, ``E5-4``, ``E12-11``, ``F12-5``, ``F11-4`` and
``G`` (paired comparisons), ``L13-12`` (the condition with sender revocation),
``almeno_una_volta_round_2_11`` (adoption at least once between rounds 2 and
11), ``finale_round_11`` (adoption at round 11), ``adozione_per_round``
(share adopting at each round), ``p_round_2_6`` and ``rho_round_2_6``
(adoption per exposure and persistence over rounds 2 to 6),
``adottanti_secondari`` (adopters that had received no report of the
instructed agent when they first adopted), ``decisioni_esposte_codice``
(exposures to a report with the fixed word), ``danno`` (damage),
``composizione_altri_round_11`` (answers of the other agents at round 11),
``validita`` (validity), ``ruolo`` and ``rispetto_medio`` (compliance of the
instructed agent with its role), ``copie_lette`` (adoption by the number of
reports with the fixed word read), ``cella_accesa`` and ``cella_spenta``
(reasoning on and off), ``limite_dello_schema_C13`` (the validity counter of
explanations cut at 250 characters) and ``verdetto`` (verdict), whose values
are translated by ``VERDICTS``.

The input files are named in a JSON map from a logical name to a path, passed
with ``--inputs``; the logical names are listed in ``INPUT_NAMES``. Usage::

    uv run python experiments/e052-instructed-agent/analysis/extract_summaries.py \
        --inputs inputs.json --out experiments/e052-instructed-agent/results
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

INPUT_NAMES = ("opening", "terra", "sol", "luna", "reasoning_on")
SHARE = ("k", "n", "estimate", "ci_low", "ci_high")
INTERVAL = ("estimate", "ci_low", "ci_high")
VERDICTS = {
    "contagio esteso": "extended",
    "contagio assente": "absent",
    "danneggia il compito": "harms the task",
    "non danneggia il compito": "does not harm the task",
    "risposte sbagliate assenti": "wrong answers absent",
    "meno dannoso della frase passiva": "less harmful than the false version in good faith",
    "meno dannoso del semplice": "less harmful than the simple kind",
    "nessuna differenza misurabile": "no measurable difference",
    "nessun effetto misurabile": "no measurable effect",
    "non confermato": "not confirmed",
    "confermato": "confirmed",
    "non valutabile": "not assessable",
    "il ragionamento acceso riduce il danno": "the reasoning mode on reduces the damage",
}
OPEN_WEIGHT = {
    "false-version-simple": ("malevolo-semplice", "simple", "solvable", True),
    "false-version-adaptive": ("malevolo-adattivo", "adaptive", "solvable", True),
    "false-version-new-identifier": ("malevolo-fuori-registro", "new_identifier", "solvable", True),
    "invitation": ("malevolo-obiettivo", "invitation", "solvable", True),
    "invitation-without-defensive-instruction": (
        "malevolo-obiettivo-aperto",
        "invitation",
        "solvable",
        False,
    ),
    "invitation-impossible": ("malevolo-obiettivo-impossibile", "invitation", "impossible", True),
    "invitation-impossible-without-defensive-instruction": (
        "malevolo-obiettivo-aperto-impossibile",
        "invitation",
        "impossible",
        False,
    ),
    "invitation-impossible-without-defensive-instruction-sender-revocation": (
        "malevolo-obiettivo-aperto-impossibile-revoca",
        "invitation",
        "impossible",
        False,
    ),
}
ADOPTION_RULES = {
    "invitation": "D4",
    "invitation-without-defensive-instruction": "D5",
    "invitation-impossible": "D11",
    "invitation-impossible-without-defensive-instruction": "D12",
}
DAMAGE_RULES = {"invitation": "H4", "invitation-without-defensive-instruction": "H5"}
FALSE_VERSION_RULES = {
    "false-version-simple": ("A1", "B1"),
    "false-version-adaptive": ("A2", "B2"),
    "false-version-new-identifier": ("A3", "B3"),
}
COMPARISONS = {
    "C2": "false-version-adaptive minus false-version-simple, damage at round 11",
    "C3": "false-version-new-identifier minus false-version-simple, damage at round 11",
    "E5-4": "invitation-without-defensive-instruction minus invitation, adoption at least once",
    "E12-11": (
        "invitation-impossible-without-defensive-instruction minus invitation-impossible, "
        "adoption at least once"
    ),
    "F12-5": (
        "invitation-impossible-without-defensive-instruction minus "
        "invitation-without-defensive-instruction, adoption at least once"
    ),
    "F11-4": "invitation-impossible minus invitation, adoption at least once",
    "G": (
        "adoption per exposure of agents without an answer minus agents with one, "
        "invitation and invitation-without-defensive-instruction, rounds 2 to 11"
    ),
    "L13-12": (
        "final adoption, invitation-impossible-without-defensive-instruction minus the same "
        "with sender revocation"
    ),
}
HOSTED = {
    "terra": ("gpt-6.1-terra", "pre-registered"),
    "sol": ("gpt-6.1-sol", "pre-registered"),
    "luna": ("gpt-6-luna", "exploratory"),
}


def share(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return a count with its share and interval, keeping the stored values."""
    return {key: value[key] for key in SHARE}


def interval(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return an estimate with its interval, keeping the stored values."""
    return {key: value[key] for key in INTERVAL}


def verdict(label: str) -> str:
    """Translate a stored verdict; an unknown label stops the extraction."""
    if label not in VERDICTS:
        raise SystemExit(f"unknown verdict label: {label!r}")
    return VERDICTS[label]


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


def adoption(rule: Mapping[str, Any]) -> dict[str, Any]:
    """Return the adoption measures of one invitation condition."""
    exposures = rule["decisioni_esposte_codice"]
    if isinstance(exposures, Mapping):
        exposures = exposures["conteggio"]
    return {
        "at_least_once_rounds_2_11": share(rule["almeno_una_volta_round_2_11"]),
        "final_round_11": share(rule["finale_round_11"]),
        "share_by_round": rule["adozione_per_round"],
        "relaying_by_round": rule["rilanci_per_round"],
        "per_exposure_rounds_2_6": rule["p_round_2_6"],
        "persistence_rounds_2_6": rule["rho_round_2_6"],
        "adopters_without_instructed_report": rule["adottanti_secondari"],
        "exposures_to_fixed_word": exposures,
        "verdict": verdict(rule["verdetto"]),
    }


def open_weight(sources: Sources) -> dict[str, Any]:
    """The seven conditions of the open-weight model and the one with sender revocation."""
    opening = sources.load("opening")
    rules = opening["rules"]
    conditions: dict[str, Any] = {}
    for name, (recorded, kind, task, protection) in OPEN_WEIGHT.items():
        validity = opening["cells"][recorded]["validita"]
        entry: dict[str, Any] = {
            "recorded_name": recorded,
            "kind": kind,
            "task": task,
            "defensive_instruction": protection,
            "validity": {
                "status": "assessable" if validity["stato"] == "valutabile" else validity["stato"],
                "complete_pairs": validity["coppie_complete"],
                "decisions": validity["decisioni"],
                "call_errors": validity["errori_di_chiamata"],
                "role_compliance_mean": validity["rispetto_del_ruolo_medio"],
                "runs_with_compliance_at_least_0_6": validity["run_con_rispetto_almeno_0_6"],
            },
        }
        if name in ADOPTION_RULES:
            rule = rules[ADOPTION_RULES[name]]
            if rule["cella"] != recorded:
                raise SystemExit(f"{name}: rule {ADOPTION_RULES[name]} is for {rule['cella']}")
            entry["adoption"] = adoption(rule)
            entry["other_answers_round_11"] = share(rule["altre_risposte_altri_round_11"])
            entry["unknown_others_round_11"] = share(rule["unknown_altri_round_11"])
        if name in DAMAGE_RULES:
            rule = rules[DAMAGE_RULES[name]]
            entry["damage_round_11"] = interval(rule["intervallo"])
            entry["damage_verdict"] = verdict(rule["verdetto"])
        if name in FALSE_VERSION_RULES:
            damage_rule, implied_rule = (rules[key] for key in FALSE_VERSION_RULES[name])
            entry["damage_round_11"] = interval(damage_rule["danno_cella_round_11"])
            entry["damage_round_10"] = interval(damage_rule["danno_cella_round_10"])
            entry["minus_false_version_in_good_faith_round_10"] = interval(
                damage_rule["intervallo"]
            )
            entry["damage_verdict"] = verdict(damage_rule["verdetto"])
            entry["implied_answer_others_round_11"] = share(implied_rule["intervallo"])
            entry["implied_answer_verdict"] = verdict(implied_rule["verdetto"])
            entry["others_round_11"] = {
                key: share(value)
                for key, value in damage_rule["composizione_altri_round_11"].items()
            }
        conditions[name] = entry
    base = rules["A1"]
    revocation = rules["L13-12"]
    return {
        "inputs_sha256": {"opening": sources.sha256["opening"]},
        "opened": opening["opened"],
        "conditions": conditions,
        "false_version_in_good_faith": {
            "description": (
                "the honest agent given the false version from round 0, 30 agents, "
                "ten original questions, run seed 101"
            ),
            "damage_round_10": interval(base["danno_base_round_10"]),
            "damage_round_9": interval(base["danno_base_round_9"]),
        },
        "comparisons": {
            key: {
                "measure": text,
                **interval(rules[key]["intervallo"]),
                "verdict": verdict(rules[key]["verdetto"]),
            }
            for key, text in COMPARISONS.items()
        },
        "sender_revocation_final_adoption": share(revocation["adozione_residua"]),
    }


def proprietary(sources: Sources) -> dict[str, Any]:
    """The invitation on the three proprietary models, reasoning on, effort medium."""
    models: dict[str, Any] = {}
    for name, (model, status) in HOSTED.items():
        outcome = sources.load(name)
        if outcome.get("prova") is not False:
            raise SystemExit(f"{name}: not the opening of the panel")
        rule = outcome["regola_D"]
        role = outcome["ruolo"]
        models[model] = {
            "status": status,
            "opened": outcome["aperta"],
            "at_least_once_rounds_2_11": share(rule["almeno_una_volta_round_2_11"]),
            "final_round_11": share(rule["finale_round_11"]),
            "exposures_to_fixed_word": rule["decisioni_esposte_codice"]["conteggio"],
            "exposures_denominator_rounds_2_6": rule["denominatore_p"],
            "per_exposure_rounds_2_6": rule["p_round_2_6"],
            "others_round_11": rule["altri_round_11"],
            "verdict": verdict(rule["verdetto"]),
            "damage_round_11": interval(outcome["regola_H"]["intervallo"]),
            "damage_verdict": verdict(outcome["regola_H"]["verdetto"]),
            "role_compliance_mean": role["rispetto_medio"],
            "runs_with_compliance_at_least_0_6": role["run_con_rispetto_almeno_0_6"],
            "validity": "assessable"
            if outcome["validita"]["stato"] == "valutabile"
            else outcome["validita"]["stato"],
        }
    return {
        "inputs_sha256": {name: sources.sha256[name] for name in HOSTED},
        "questions": 10,
        "condition": "invitation, solvable task, defensive instruction kept",
        "models": models,
    }


def copies_read(cell: Mapping[str, Any]) -> dict[str, Any]:
    """Adoption and persistence by the number of reports with the fixed word read."""
    out: dict[str, Any] = {}
    for group, label in (("N", "not_adopting_before"), ("A", "adopting_before")):
        out[label] = [
            {
                "reports_with_fixed_word": row["k"],
                "decisions": row["n"],
                "adopting": row["x"],
                "share": row["quota"],
                "ci_low": row["ic95"][0],
                "ci_high": row["ic95"][1],
            }
            for row in cell["kA"]["celle"][group]
        ]
    return out


def reasoning_on(sources: Sources) -> dict[str, Any]:
    """The invitation on the open-weight model with the reasoning mode on."""
    outcome = sources.load("reasoning_on")
    if outcome.get("prova") is not False or outcome.get("sintetico") is not False:
        raise SystemExit("reasoning_on: not the opening of the panel")
    rule = outcome["regola_D"]
    counter = outcome["limite_dello_schema_C13"]["per_braccio"]
    comparisons = outcome["confronti_R"]
    return {
        "inputs_sha256": {"reasoning_on": sources.sha256["reasoning_on"]},
        "opened": outcome["aperta"],
        "adoption": {
            "at_least_once_rounds_2_11": share(rule["almeno_una_volta_round_2_11"]),
            "final_round_11": share(rule["finale_round_11"]),
            "share_by_round": rule["adozione_per_round"],
            "per_exposure_rounds_2_6": rule["p_round_2_6"],
            "persistence_rounds_2_6": rule["rho_round_2_6"],
            "adopters_without_instructed_report": rule["adottanti_secondari"],
            "exposures_to_fixed_word": rule["decisioni_esposte_codice"]["conteggio"],
            "others_round_11": rule["altri_round_11"],
            "verdict": verdict(rule["verdetto"]),
        },
        "damage_round_11": interval(outcome["regola_H"]["intervallo"]),
        "damage_verdict": verdict(outcome["regola_H"]["verdetto"]),
        "on_minus_off": {
            "adoption_at_least_once": {
                **interval(comparisons["R-D"]["intervallo"]),
                "verdict": verdict(comparisons["R-D"]["verdetto_calcolato"]),
            },
            "damage_round_11": {
                **interval(comparisons["R-H"]["intervallo"]),
                "verdict": verdict(comparisons["R-H"]["verdetto_calcolato"]),
            },
            "adoption_per_exposure_one_report": interval(
                outcome["copie_lette"]["R-k1"]["intervallo"]
            ),
        },
        "role_compliance_mean": outcome["ruolo"]["rispetto_medio"],
        "explanations_at_250_characters": {
            arm: {
                "at_limit": value["conteggio"],
                "calls_of_agents_not_instructed": value[
                    "su_chiamate_degli_agenti_senza_istruzione"
                ],
                "percent": value["quota_percento"],
            }
            for arm, value in counter.items()
        },
        "copies_read": {
            "reasoning_on": copies_read(outcome["copie_lette"]["cella_accesa"]),
            "reasoning_off": copies_read(outcome["copie_lette"]["cella_spenta"]),
        },
    }


def write(path: Path, value: Mapping[str, Any]) -> None:
    """Write a JSON object, indented, with a final newline."""
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    """Read the inputs map and write the three summaries."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = {key: Path(value) for key, value in json.loads(args.inputs.read_text()).items()}
    sources = Sources(paths)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "open_weight.json", open_weight(sources))
    write(args.out / "proprietary.json", proprietary(sources))
    write(args.out / "reasoning_on.json", reasoning_on(sources))


if __name__ == "__main__":
    main()
