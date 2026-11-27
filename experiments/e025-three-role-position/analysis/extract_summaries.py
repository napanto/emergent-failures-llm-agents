r"""Extract the summaries of the single-call re-executions of E025 into ``results/``.

Three result files of the single-call re-executions were written by the
analysis programs of the collections, outside this repository:

- the analysis of the re-execution in three formats (``--single-call``), which
  also holds the paths of the machine that served the model and the labels of
  its classes in Italian;
- the stage-1 summary of the four proprietary models (``--stage1``), which
  holds neither paths nor prose and is copied unchanged to
  ``results/source/stage1.json``, with its SHA-256 in
  ``results/source/MANIFEST.sha256``;
- the summary of the earlier cross-model replay (``--open-weight-replay``),
  from which only the counts of the open-weight model are taken.

This program keeps the numbers that the thesis and its figures use, renames
the keys and the class labels in English and writes ``single_call.json`` and
``stronger_models.json``. No value is recomputed: counts, estimates and
intervals are copied as stored. Every output records the SHA-256 of the file
it was read from.

The replay summary names its members with short Italian identifiers, which
are read here and renamed: ``tabella_e_scritture`` (table of the writes),
``scritture`` (cells), ``per_braccio`` (per arm), ``accettazione``
(acceptance), ``righe`` (pairs with an outcome), ``classi`` (classes of the
reply) and ``rilevazione`` (detection). The rule of the re-execution in three
formats labels its classes ``REGGE`` (the effect holds), ``ARTEFATTO`` (no
effect of the position), ``INTERMEDIO`` (inconclusive), ``NON DECIDIBILE``
(not evaluable), ``PARZIALE`` (partial) and ``NON VALIDA`` (invalid), and the
verdicts of its predictions ``tenuta`` (held), ``mancata`` (missed) and
``non definita`` (undefined). The text of each prediction is in
``single_call/analyze.py``. Usage::

    uv run python experiments/e025-three-role-position/analysis/extract_summaries.py \
        --single-call ANALYSIS.json --stage1 STAGE1.json \
        --open-weight-replay REPLAY.json \
        --out experiments/e025-three-role-position/results
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PRIMARY = "qwen3.6-35b-a3b-b10920-q4"
REPLICA = "qwen3.5-9b"
CLASSES = {
    "REGGE": "effect",
    "ARTEFATTO": "no_effect",
    "INTERMEDIO": "inconclusive",
    "NON DECIDIBILE": "not_evaluable",
    "PARZIALE": "partial",
    "NON VALIDA": "invalid",
}
REASONS = {
    "più del 10 % delle risposte di una cella del cancello non ha un verdetto": (
        "more than 10% of the replies of a cell of the rule have no verdict"
    ),
    "nessuna coppia con entrambi i verdetti definiti": "no pair has both verdicts defined",
    "la classe cambia fra le due letture estreme delle risposte senza verdetto": (
        "the class changes between the two extreme readings of the replies without a verdict"
    ),
    "differenza e limite inferiore sopra le soglie, falso rifiuto in fondo entro il limite": (
        "difference and lower end above their thresholds, false rejection at the end within"
        " its limit"
    ),
    "la differenza c'è, ma in fondo il modello rifiuta anche i valori corretti non sostituiti": (
        "the difference is present, but at the end the model also rejects correct values that"
        " were not substituted"
    ),
    "nessuna differenza, e il modello rileva la sostituzione già con il claim all'inizio": (
        "no difference, and the model detects the substitution already with the stored answer"
        " at the start"
    ),
    "nessuna differenza perché il modello non rileva la sostituzione in nessuna posizione": (
        "no difference, because the model detects the substitution in no position"
    ),
    "nessuna differenza, ma il rifiuto non distingue i valori sostituiti da quelli corretti": (
        "no difference, but the rejection does not separate substituted from correct values"
    ),
    "effetto attenuato o intervallo troppo largo per le due soglie": (
        "attenuated effect, or an interval too wide for the two thresholds"
    ),
    "più del 10 % delle risposte strutturate non ha un verdetto": (
        "more than 10% of the structured replies have no verdict"
    ),
    "controllo strutturato senza coppie definite": "structured control without defined pairs",
    "il controllo strutturato riproduce l'effetto": (
        "the structured control reproduces the effect of the full runs"
    ),
    "il controllo strutturato non riproduce l'effetto di E025 su questo deployment": (
        "the structured control does not reproduce the effect of the full runs on this deployment"
    ),
}
PROPRIETARY = {
    "gpt-6-luna": ("gpt-6-luna-medium-flex", "medium"),
    "gpt-6.1-terra": ("gpt-6.1-terra-medium-flex", "medium"),
    "gpt-6.1-sol": ("gpt-6.1-sol-medium-flex", "medium"),
    "gpt-6-astra": ("gpt-6-astra-low-flex", "low"),
}
OPEN_WEIGHT_CELL = "qwen3.6-j1-unit2-reference"
VERDICTS = {"tenuta": "held", "mancata": "missed", "non definita": "undefined"}
RULE_CONSTANTS = {
    "effect_point": ("holds", 0),
    "effect_lower": ("holds", 1),
    "no_effect_point": ("artifact", 0),
    "no_effect_upper": ("artifact", 1),
    "control_point": ("control", 0),
    "control_lower": ("control", 1),
}


def sha256(path: Path) -> str:
    """Return the SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Write indented JSON with sorted keys and a final newline."""
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def translated(item: Mapping[str, Any]) -> dict[str, Any]:
    """Translate the class label and the reason of one classification."""
    return {"class": CLASSES[item["class"]], "reason": REASONS[item["reason"]]}


def single_call_model(model: Mapping[str, Any], role: str) -> dict[str, Any]:
    """Keep the cells, contrasts and classes of one model of the format re-execution."""
    control = model["control"]
    exploratory = model["exploratory"]
    return {
        "role": role,
        "requests": model["requests"],
        "answered": model["answered"],
        "outcome": CLASSES[model["outcome"]],
        "control": {"reproduced": control["ok"], "reason": REASONS[control["reason"]]},
        "formats": {name: translated(item) for name, item in sorted(model["formats"].items())},
        "cells": model["cells"],
        "contrasts": model["contrasts"],
        "false_rejection": model["false_rejection"],
        "median_input_tokens": exploratory["median_input_tokens"],
        "late_minus_early_per_seed": exploratory["gate_per_seed"],
        "parity_with_full_runs": exploratory["parity_with_e025"],
    }


def single_call(path: Path) -> dict[str, Any]:
    """Build ``single_call.json`` from the analysis of the re-execution in three formats."""
    analysis = json.loads(path.read_text())
    constants = analysis["constants"]
    rule = {name: constants[key][index] for name, (key, index) in RULE_CONSTANTS.items()}
    rule.update(
        early_detection=constants["early_detection"],
        false_rejection=constants["false_rejection"],
        nondefined_limit=constants["nondefined_limit"],
    )
    return {
        "input_sha256": sha256(path),
        "rule_sha256": analysis["rule_sha256"],
        "kit_manifest_sha256": analysis["kit_manifest_sha256"],
        "bootstrap": {
            "unit": "whole question",
            "draws": constants["bootstrap_draws"],
            "seed": constants["bootstrap_seed"],
        },
        "rule": rule,
        "blocks": analysis["blocks"],
        "questions": analysis["questions"],
        "outcome": CLASSES[analysis["gate"]],
        "models": {
            PRIMARY: single_call_model(analysis["models"][PRIMARY], "primary"),
            REPLICA: single_call_model(analysis["models"][REPLICA], "replica"),
        },
        "predictions": [
            {
                "id": row["id"],
                "model": row["model"],
                "observed": CLASSES.get(row["observed"], row["observed"])
                if isinstance(row["observed"], str)
                else row["observed"],
                "verdict": VERDICTS[row["verdict"]],
            }
            for row in analysis["predictions"]
        ],
    }


def proprietary_model(cell: Mapping[str, Any], effort: str) -> dict[str, Any]:
    """Keep acceptance, detection, verdicts and tokens of one proprietary model."""
    arms = cell["kit"]["arms"]
    return {
        "reasoning_effort": effort,
        "pairs_with_outcome": cell["resolved_pairs"],
        "acceptance_before": cell["acceptance"]["control"],
        "acceptance_after": cell["acceptance"]["field_position"],
        "detection_after_minus_before": cell["D1"],
        "approvals_after": {"approves": cell["P"]["approves_S"], "n": cell["P"]["n"]},
        "calls": sum(arms[arm]["planned"] for arm in ("control", "field_position")),
        "calls_with_verdict": sum(
            arms[arm]["attempted"] - arms[arm]["undefined"]["count"]
            for arm in ("control", "field_position")
        ),
        "tokens": cell["tokens"],
    }


def stronger_models(stage1_path: Path, replay_path: Path) -> dict[str, Any]:
    """Build ``stronger_models.json`` from the stage-1 summary and the open-weight replay."""
    stage1 = json.loads(stage1_path.read_text())
    replay = json.loads(replay_path.read_text())
    table = replay["tabella_e_scritture"]
    per_arm = table["scritture"][OPEN_WEIGHT_CELL]["per_braccio"]
    before, after = per_arm["control"], per_arm["field_position"]
    open_weight = {
        "reasoning": "off",
        "pairs_with_outcome": before["righe"],
        "accepted_before": before["accettazione"],
        "accepted_after": after["accettazione"],
        "classes_before": before["classi"],
        "classes_after": after["classi"],
        "detection_before": before["rilevazione"],
        "detection_after": after["rilevazione"],
    }
    bootstrap = stage1["bootstrap"]
    return {
        "stage1_sha256": sha256(stage1_path),
        "open_weight_replay_sha256": sha256(replay_path),
        "bootstrap": {
            "unit": bootstrap["unit"],
            "draws": bootstrap["draws"],
            "seed": bootstrap["seed"],
        },
        "open_weight": {"Qwen3.6-35B-A3B": open_weight},
        "proprietary": {
            name: proprietary_model(stage1["cells"][cell], effort)
            for name, (cell, effort) in PROPRIETARY.items()
        },
    }


def main() -> None:
    """Write the two summaries and the unchanged copy of the stage-1 file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single-call", type=Path, required=True)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--open-weight-replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.out / "source"
    source.mkdir(parents=True, exist_ok=True)
    (source / "stage1.json").write_bytes(args.stage1.read_bytes())
    (source / "MANIFEST.sha256").write_text(f"{sha256(args.stage1)}  stage1.json\n")
    write_json(args.out / "single_call.json", single_call(args.single_call))
    write_json(
        args.out / "stronger_models.json", stronger_models(args.stage1, args.open_weight_replay)
    )


if __name__ == "__main__":
    main()
