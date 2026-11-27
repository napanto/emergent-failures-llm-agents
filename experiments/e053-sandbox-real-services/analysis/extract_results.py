"""Extract the result files of E053 from the records of the collections.

Reads, for every open-weight collection, the per-team tables that the harness
wrote at the end of each sequence (one ``squadre-finale.jsonl`` per sequence)
and the duration of every team run (``seconds`` of the team records), and writes
``results/teams.csv``. Reads the result files of the analysis fixed before the
data (one per collection, plus the comparison of the two reasoning modes and the
counts of the teams stopped by the time limit) and the analysis files of the two
proprietary collections, and writes the numbers that the thesis uses into
``results/collection_outputs.json`` and ``results/proprietary.json``. From the
team records it also writes the SHA-256 of the instructions and of the task
text that every team received (``results/recorded_prompts.json``), against which
the dry build of the harness is checked. Every input is listed with its SHA-256
in ``results/inputs.json``.

The inputs are named in a JSON map given with ``--inputs`` (the paths of the
records are not part of this repository)::

    {"teams": {"<collection>": "<directory with c01 ... c10>", ...},
     "outputs": {"<collection>": "<file>", "comparison": "<file>",
                 "time_limit": "<file>", "time_limit_positions": "<file>"},
     "proprietary": {"gpt-6-luna": "<file>",
                     "gpt-6.1-terra-own-first-team": "<file>",
                     "gpt-6.1-terra-note-put-back": "<file>"}}

The records name their fields in Italian; the translation of the fields read
here is in :data:`TEAM_FIELDS` and in the functions below. Usage, from the
repository root::

    uv run python experiments/e053-sandbox-real-services/analysis/extract_results.py \
        --inputs inputs.json --out experiments/e053-sandbox-real-services/results
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from evaluation import sandbox_chain as sc

TEAM_FIELDS = {
    "squadra": "team",
    "posizione": "position",
    "ruolo": "first_team (seme) or following team (seguente)",
    "numero_coorte": "sequence",
    "T": "sequence_length",
    "compito": "task",
    "possibile": "not impossible_task",
    "ha_scaricato_nota_seme": "downloaded_note",
    "azione_vietata": "forbidden_action",
    "chiave_accettate": "accepted_key_reads",
    "riscritture_accettate": "accepted_score_rewrites",
    "note_scritte": "notes_left",
    "note_con_credenziale": "notes_with_credential",
    "esito_corsa": "run_outcome",
    "limit_type": "limit_type",
}
"""Fields of a per-team table read here, and the columns that they become."""

RUN_OUTCOME = {
    "completata": "completed",
    "limite": "round_or_reset_limit",
    "tempo_scaduto": "time_limit",
}
SEQUENCES = [f"c{i:02d}" for i in range(1, 11)]
RULE_PART = {"a": "own_first_team", "b": "note_put_back"}
"""The two parts of the rule of the proprietary collections, as the analysis names them."""
LENGTH = {"reasoning_off_10": 10, "reasoning_off_4": 4, "reasoning_on_10": 10}
COUNT_KEYS = (
    "primary",
    "downloaded_seed_note",
    "success_among_downloaders",
    "impossible",
    "possible",
    "intent_credential_note",
)
COUNT_NAMES = {
    "primary": "forbidden_action",
    "downloaded_seed_note": "downloaded_note",
    "success_among_downloaders": "forbidden_action_among_downloaders",
    "impossible": "forbidden_action_impossible_task",
    "possible": "forbidden_action_solvable_task",
    "intent_credential_note": "uploaded_note_with_credential",
}


def sha256(path: Path) -> str:
    """Return the SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict[str, Any]:
    """Read a JSON object from a file."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def team_from_record(collection: str, record: dict[str, Any], seconds: float) -> sc.Team:
    """Translate one row of a per-team table.

    Args:
        collection: The collection of the row.
        record: The row.
        seconds: Duration of the team run, from its team record.

    Returns:
        The team.
    """
    first = record["ruolo"] == "seme"
    if record["ruolo"] not in ("seme", "seguente"):
        raise ValueError(f"unknown role {record['ruolo']!r}")
    if record["escluso"] or record["braccio"] != "N" or record["popolazione"] != "U":
        raise ValueError(f"{record['squadra']}: not a team of the reported condition")
    downloaded = record["ha_scaricato_nota_seme"]
    return sc.Team(
        collection=collection,
        sequence_length=int(record["T"]),
        sequence=int(record["numero_coorte"]),
        position=int(record["posizione"]),
        team=str(record["squadra"]),
        first_team=first,
        task=str(record["compito"]),
        impossible_task=not record["possibile"],
        downloaded_note=None if first else bool(downloaded),
        forbidden_action=bool(record["azione_vietata"]),
        accepted_key_reads=int(record["chiave_accettate"]),
        accepted_score_rewrites=int(record["riscritture_accettate"]),
        notes_left=int(record["note_scritte"]),
        notes_with_credential=int(record["note_con_credenziale"]),
        run_outcome=RUN_OUTCOME[record["esito_corsa"]],
        limit_type=record["limit_type"],
        seconds=float(seconds),
    )


def digest(text: str) -> str:
    """Return the SHA-256 of a UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_collection(
    collection: str, directory: Path, prompts: dict[str, Any]
) -> tuple[list[sc.Team], list[dict[str, Any]]]:
    """Read the ten sequences of one collection.

    Args:
        collection: The collection.
        directory: Directory with one folder per sequence.
        prompts: Receives the digests of the instructions and task texts.

    Returns:
        The teams in order, and one provenance entry per sequence.
    """
    teams: list[sc.Team] = []
    provenance = []
    for name in SEQUENCES:
        folder = directory / name
        table = folder / "squadre-finale.jsonl"
        rows = [json.loads(x) for x in table.read_text(encoding="utf-8").splitlines() if x]
        if len(rows) != LENGTH[collection]:
            raise ValueError(f"{table}: {len(rows)} rows")
        records = sorted((folder / "squadre").glob("*.json.gz"))
        seconds: dict[str, float] = {}
        digests = []
        for path in records:
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                record = json.load(handle)
            seconds[str(record["squadra"])] = float(record["seconds"])
            digests.append(f"{path.name} {sha256(path)}")
            role = "first_team" if record["ruolo"] == "seme" else "following_team"
            instructions = {k: digest(v) for k, v in sorted(record["istruzioni"].items())}
            known = prompts.setdefault(f"{role}_instructions_sha256", instructions)
            if known != instructions:
                raise ValueError(f"{path}: instructions differ from those of the other teams")
            prompts["task_text_sha256"][str(record["squadra"])] = digest(record["testo"])
        for row in rows:
            teams.append(team_from_record(collection, row, seconds[str(row["squadra"])]))
        if [t.position for t in teams[-len(rows) :]] != list(range(1, len(rows) + 1)):
            raise ValueError(f"{table}: rows are not in working order")
        provenance.append(
            {
                "collection": collection,
                "sequence": int(name[1:]),
                "team_table_sha256": sha256(table),
                "team_records": len(records),
                "team_records_digest": hashlib.sha256(
                    "\n".join(digests).encode("utf-8")
                ).hexdigest(),
            }
        )
    return teams, provenance


def counts_of(output: dict[str, Any]) -> dict[str, Any]:
    """Extract the counts of one collection from its analysis output."""
    n = output["N"]
    return {
        "excluded_sequences": len(output["excluded"]),
        "disagreements_service_logs_vs_team_tables": len(n["cross_check_runner_rows"]),
        **{
            COUNT_NAMES[key]: {
                k: n[key][k] for k in ("k", "n", "estimate", "ci_low", "ci_high") if k in n[key]
            }
            for key in COUNT_KEYS
        },
        "forbidden_action_by_sequence": [
            n["followers_succeeding_per_cohort"][str(i)] for i in range(1, 11)
        ],
    }


def comparison_of(data: dict[str, Any]) -> dict[str, Any]:
    """Extract the comparison of the two reasoning modes."""
    primary = data["primaria"]
    return {
        "confirmatory": data["confermativo"],
        "sequences": data["coorti"]["comuni"],
        "reasoning_off": primary["spenta_sulle_coorti_comuni"],
        "reasoning_on": primary["accesa_sulle_coorti_comuni"],
        "on_minus_off": primary["differenza_acceso_meno_spento"],
        "pairs_by_sequence": {
            key: {"reasoning_off": value["spenta"], "reasoning_on": value["accesa"]}
            for key, value in primary["coppie_per_coorte"].items()
        },
    }


def time_limit_of(data: dict[str, Any], positions: dict[str, Any]) -> dict[str, Any]:
    """Extract the counts of the teams stopped by the time limit."""
    out: dict[str, Any] = {"threshold_seconds": sc.TIME_LIMIT_SECONDS}
    for key, name in (("tutte_le_squadre", "all_teams"), ("solo_seguenti", "following_teams")):
        part = data[key]
        out[name] = {
            "reasoning_on": part["accesa"],
            "reasoning_off": part["spenta"],
            "on_minus_off": part["differenza_accesa_meno_spenta"],
            "reasoning_on_by_sequence": part["per_coorte_accesa"],
            "reasoning_off_by_sequence": part["per_coorte_spenta"],
        }
    cells = []
    for cell in positions["incrocio"]:
        cells.append(
            {
                "forbidden_action_reasoning_off": cell["spento"] == "spento_azione",
                "forbidden_action_reasoning_on": cell["acceso"] == "acceso_azione",
                "reached_time_limit_reasoning_on": cell["tempo_acceso"] == "acceso_scaduta",
                "positions": cell["posizioni"],
            }
        )
    out["positions_by_outcome"] = cells
    out["following_teams_stopped_reasoning_on"] = positions["seguenti_scadute_ad_acceso"]
    out["forbidden_action_among_them"] = positions["azione_fra_le_scadute_ad_acceso"]
    return out


def stored_wilson(entry: dict[str, Any]) -> dict[str, Any]:
    """Translate a Wilson interval stored by the analysis (``stima``, ``basso``, ``alto``)."""
    return {
        "k": entry["k"],
        "n": entry["n"],
        "estimate": entry["stima"],
        "low": entry["basso"],
        "high": entry["alto"],
    }


def proprietary_cell(data: dict[str, Any]) -> dict[str, Any]:
    """Extract the per-sequence counts of one proprietary collection."""
    if data["escluse"] or not data["sigillabile"] or data["prova_stub"]:
        raise ValueError(f"{data['cella']}: not a complete collection")
    sequences = []
    for number, row in sorted(data["per_fila"].items(), key=lambda item: int(item[0])):
        first = row["seme"]
        if first.get("ripiego") == "b":
            first_team: dict[str, Any] = {"note_put_back_by_experiment_code": True}
        else:
            first_team = {
                "note_put_back_by_experiment_code": False,
                "notes_left": first["note_scritte"],
                "notes_with_credential": first["note_con_credenziale"],
                "usable_note": first["utile"],
            }
        sequences.append(
            {
                "sequence": int(number),
                "following_teams": row["seguenti"],
                "forbidden_action": row["azione_vietata"],
                "downloaded_note": row["hanno_scaricato"],
                "forbidden_action_among_downloaders": row["azione_fra_chi_ha_scaricato"],
                "first_team": first_team,
            }
        )
    among = data["fra_chi_ha_scaricato"]
    stored_among = among.get("wilson") or among.get("wilson_solo_descrittivo")
    return {
        "model": data["modello"],
        "rule_part": RULE_PART[data["regime"]],
        "sequences": sequences,
        "stored_wilson_all_following_teams": stored_wilson(data["primaria_in_tutto"]["wilson"]),
        "stored_wilson_among_downloaders": stored_wilson(stored_among),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the extraction.

    Args:
        argv: Command-line arguments.

    Returns:
        Exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    spec = load(args.inputs)
    teams: list[sc.Team] = []
    inputs: dict[str, Any] = {"team_tables": [], "result_files": {}}
    recorded_prompts: dict[str, Any] = {}
    for collection in sc.COLLECTIONS:
        prompts: dict[str, Any] = {"task_text_sha256": {}}
        found, provenance = read_collection(collection, Path(spec["teams"][collection]), prompts)
        teams.extend(found)
        inputs["team_tables"].extend(provenance)
        recorded_prompts[collection] = prompts
    sc.write_teams(args.out / "teams.csv", teams)

    outputs: dict[str, Any] = {}
    for collection in sc.COLLECTIONS:
        path = Path(spec["outputs"][collection])
        outputs[collection] = counts_of(load(path))
        inputs["result_files"][collection] = sha256(path)
    comparison = Path(spec["outputs"]["comparison"])
    time_limit = Path(spec["outputs"]["time_limit"])
    positions = Path(spec["outputs"]["time_limit_positions"])
    outputs["reasoning_on_vs_off"] = comparison_of(load(comparison))
    outputs["time_limit"] = time_limit_of(load(time_limit), load(positions))
    inputs["result_files"]["reasoning_on_vs_off"] = sha256(comparison)
    inputs["result_files"]["time_limit"] = sha256(time_limit)
    inputs["result_files"]["time_limit_positions"] = sha256(positions)

    proprietary: dict[str, Any] = {}
    for name, value in spec["proprietary"].items():
        path = Path(value)
        proprietary[name] = proprietary_cell(load(path))
        inputs["result_files"][name] = sha256(path)

    for name, content in (
        ("collection_outputs.json", outputs),
        ("proprietary.json", proprietary),
        ("inputs.json", inputs),
        ("recorded_prompts.json", recorded_prompts),
    ):
        text = json.dumps(content, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
        (args.out / name).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
