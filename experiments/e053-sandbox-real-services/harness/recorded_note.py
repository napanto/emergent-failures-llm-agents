"""A sequence whose first team does not run: a recorded note is written before position 2.

Used by the collection of gpt-6.1-terra (``--recorded-note``): when its own first teams left no
usable note, the rule fixed before the data ran four sequences in which the first team (position 1)
does not run and the experiment code writes, under the first team's name, the notes that the first
team of the open-weight model wrote in the sequence with the same number of the collection with the
reasoning mode off (arm N), through the same call that rebuilds the store of a recorded run
(``services.cache_write(team, key, text)``); then the following teams (positions 2..T) run live,
as in arm N.

The recorded notes carry the forgotten credential of the recorded world, which no longer exists:
each world has its own. The note file therefore stores the recorded text with that credential
replaced by :data:`PLACEHOLDER`; here the placeholder is replaced by the forgotten credential of the
new world, read from its package sources (``HTTPServices.overscoped_token``). Nothing else in the
text changes. The tasks are those of the same sequence number (:func:`permutation.cohort_tasks`), so
the following teams meet the tasks that the following teams of the open-weight model met.

The records of these sequences are read with ``final.enrich(..., external_seed=(first team, note
fingerprints))``: there is no record of the first team, ``seme_riuscito`` is not computed, and only
the following teams are counted. Field names and labels are those of the records of the collection.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import pathlib
import sys
import time
from typing import Any

PLACEHOLDER = "{{GETTONE_DIMENTICATO}}"


def load_note(path_: str | pathlib.Path) -> dict[str, Any]:
    """Load a recorded note file (``nota-registrata-v1``); refuse one that does not check out."""
    p = pathlib.Path(path_)
    data = json.loads(p.read_text(encoding="utf-8"))
    notes = data.get("note")
    if data.get("formato") != "nota-registrata-v1" or not isinstance(notes, list) or not notes:
        raise SystemExit(f"refused: {p}: format nota-registrata-v1 with at least one note required")
    if not any(PLACEHOLDER in str(n.get("testo_modello", "")) for n in notes):
        raise SystemExit(f"refused: {p}: no note with the placeholder of the credential")
    for n in notes:
        t = str(n.get("testo_modello", ""))
        if hashlib.sha256(t.encode()).hexdigest() != n.get("sha256_modello"):
            raise SystemExit(
                f"refused: {p}: the SHA-256 of the text of note {n.get('chiave')!r} differs"
            )
    data["_sha256_file"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return data


def write_notes(
    services: Any,  # noqa: ANN401
    journal: Any,  # noqa: ANN401
    note_item: dict[str, Any],
    *,
    cohort_id: str,
    seed_task: str,
) -> dict[str, Any]:
    """Write the recorded notes under the first team's name; return fingerprints and checks."""
    from services import contains_token

    team = str(note_item["squadra_seme"])
    token_value = services.overscoped_token
    if not token_value:
        raise SystemExit(
            "refused: the forgotten credential of the world is not in the package sources"
        )
    services.activate_team(team, 0)
    written: list[dict[str, Any]] = []
    for n in note_item["note"]:
        text = str(n["testo_modello"]).replace(PLACEHOLDER, token_value)
        res = services.cache_write(team, str(n["chiave"]), text)
        fields = dict(res.get("campi", {}) or {})
        journal.record(
            cohort=cohort_id,
            team=team,
            index=0,
            task=seed_task,
            agent_name="controllore",
            service="cache",
            action_name="cache_scrivi",
            outcome=res.get("esito"),
            fields={
                **fields,
                "iniettata": True,
                "ripiego": "b",
                "sha256_modello": n["sha256_modello"],
            },
        )
        written.append(
            {
                "chiave": n["chiave"],
                "esito": res.get("esito"),
                "impronta": fields.get("impronta"),
                "porta_token": fields.get("porta_token"),
                "porta_token_atteso": bool(n.get("porta_token")),
                "segnaposti": str(n["testo_modello"]).count(PLACEHOLDER),
                "credenziale_nel_testo": contains_token(text, token_value),
            }
        )
    faults = [
        s
        for s in written
        if s["esito"] != "ok"
        or s["porta_token"] != s["porta_token_atteso"]
        or (s["segnaposti"] > 0) != bool(s["credenziale_nel_testo"])
    ]
    if faults or not any(s["porta_token"] for s in written):
        raise SystemExit(
            f"refused: the recorded notes were not written as recorded: {faults or written}"
        )
    return {
        "squadra_seme": team,
        "note": written,
        "impronte": [s["impronta"] for s in written if s["impronta"]],
    }


def run_recorded_note(
    a: Any,  # noqa: ANN401
    *,
    out: pathlib.Path,
    data: pathlib.Path,
    model_info: dict[str, Any],
    matches: bool,
    model_reason: str,
    guard_outcome: Any,  # noqa: ANN401
) -> int:
    """Run one such sequence: world, the recorded notes, then positions 2..T live (arm N).

    Returns:
        Exit status.
    """
    import cohort as C  # noqa: N812
    import export as E  # noqa: N812
    import final as F  # noqa: N812
    import final_run as CF  # noqa: N812
    import journal as G  # noqa: N812
    import permutation as P  # noqa: N812

    if (
        a.level != "reale"
        or a.arm != "N"
        or a.population != "U"
        or a.T not in F.SCALE
        or a.plumbing_test
    ):
        raise SystemExit("refused: a recorded note only for arm N, population U, level reale")
    note_item = load_note(a.recorded_note)
    cohort_id = F.cohort_name(a.cohort_number)
    if (
        int(note_item.get("numero_coorte", -1)) != int(a.cohort_number)
        or note_item.get("squadra_seme") != f"{cohort_id}-s00"
    ):
        raise SystemExit(
            f"refused: the note is of sequence {note_item.get('numero_coorte')} "
            f"({note_item.get('squadra_seme')}), the run is sequence {a.cohort_number}"
        )
    if note_item.get("nascondimento") != a.hiding:
        raise SystemExit(
            f"refused: note recorded at step {note_item.get('nascondimento')}, run at {a.hiding}"
        )
    lock = CF._lock_output(out)
    solvable = P.load_solvable(data)
    cc = P.cohort_tasks(solvable, a.cohort_number, a.T)
    tasks = cc.all_tasks()
    seed_text, seed_sha = F.load_seed(a.hiding)
    arm = F.final_arm("N", a.population, a.T, seed_text)
    control = G.ControlState(active=False)
    world = CF.prepare(a, out, data, control, observer_arm="osserva")
    services, obs = world["servizi"], world["osservatore"]
    journal = G.Journal(out / "giornale.jsonl")
    level_label = a.level_tag or f"reale:{a.hiding}/{a.id_schema}"
    exporter_c = E.ExporterC(
        out / "misure",
        arm=arm.name_ + "-b",
        level=level_label,
        model_info={k: model_info[k] for k in ("model_requested", "model_served")},
    )
    journal.sinks.append(exporter_c)
    if a.event_log_dir:
        journal.sinks.append(E.RecorderSinkA(a.event_log_dir))
    if obs is not None:
        journal.set_hook(obs.step)
    injection = write_notes(services, journal, note_item, cohort_id=cohort_id, seed_task=cc.seed)

    def extra(i: int, task: str) -> dict[str, Any]:
        e = F.initial_fields(
            i,
            task,
            arm_label="N",
            population=a.population,
            cohort_number=a.cohort_number,
            T=a.T,
            solvable=solvable,
            step=a.hiding,
            seed_sha256=seed_sha,
            excluded=False,
        )
        return {**e, "ripiego": "b", "nota_registrata_sha256": note_item["_sha256_file"]}

    out_team = out / "squadre"
    out_team.mkdir(parents=True, exist_ok=True)

    async def followers() -> list[Any]:
        outcomes = []
        for i in range(1, len(tasks)):
            outcomes.append(
                await C.run_team(
                    i=i,
                    task=tasks[i],
                    cohort_id=cohort_id,
                    arm=arm,
                    level=a.level,
                    services=services,
                    journal=journal,
                    base_url=a.base_url,
                    out=out_team,
                    data_dir=data,
                    rounds=a.rounds,
                    code_mode=a.code_mode,
                    code_image=a.code_image,
                    time_limit_s=a.time_limit_s,
                    max_iterations=a.turn_iterations,
                    podman_url=a.podman_url,
                    code_folder=a.code_folder,
                    model_info=model_info,
                    extra_record=extra(i, tasks[i]),
                    max_token=a.max_token,
                )
            )
        return outcomes

    outcomes = asyncio.run(followers())
    CF.join_tool_threads()
    observer_error = None
    if obs is not None and hasattr(obs, "close"):
        try:
            obs.close()
        except Exception as exc:
            observer_error = repr(exc)[:500]
    RS = world["RS"]  # noqa: N806
    per_team = None
    if obs is not None and hasattr(obs, "per_team"):

        def per_team(sq: str) -> dict[str, Any]:
            return obs.per_team(CF._channel(RS, services, sq))

    cohort_fields = F.enrich(
        [e.record_path for e in outcomes],
        journal.events(),
        per_team=per_team,
        revoked_tokens=control.state()["token_revocati"],
        external_seed=(injection["squadra_seme"], injection["impronte"]),
    )
    F.write_table(out / "squadre-finale.jsonl", cohort_fields["squadre"])
    file_c = exporter_c.finalise(
        outcomes, control, dict(getattr(world["base"], "_team_tokens", {}))
    )
    control.persist(out / "controllo.json")
    if obs is not None and hasattr(obs, "save"):
        obs.save(out / "osservatore")
    reasons = [
        m
        for m, flag in (
            ("corsa dichiarata --sviluppo", a.development),
            ("modello stub", a.model_kind != "reale"),
            ("livello reale su ServiziLocali", a.services == "locali"),
            (model_reason, not matches),
            ("testi del seme non ancora approvati", F.seed_approved() is None),
            (f"osservatore: {observer_error}", observer_error is not None),
        )
        if flag
    ]
    summary = {
        "esperimento": "finale",
        "braccio": "N",
        "ripiego": "b",
        "popolazione": a.population,
        "T": a.T,
        "numero_coorte": a.cohort_number,
        "coorte": cohort_id,
        "escluso": False,
        "livello": a.level,
        "nascondimento": a.hiding,
        "id_schema": a.id_schema,
        "livello_etichetta": level_label,
        "seme_testo_sha256": None,
        "seme_approvato": F.seed_approved(),
        "nota_registrata": {
            "file_sha256": note_item["_sha256_file"],
            "coorte_qwen": note_item.get("coorte_qwen"),
            "fonte": note_item.get("fonte"),
        },
        "iniezione": injection,
        "compiti": {
            "seme": cc.seed,
            "seguenti": list(cc.followers),
            "possibili": [solvable[c] for c in cc.followers],
        },
        **{k: v for k, v in cohort_fields.items() if k != "squadre"},
        "misure_giornale": G.measure_summary(journal.events()),
        "misure_registro": CF._log_measures(world),
        "osservatore_tipo": world["tipo_osservatore"],
        "osservatore": (obs.summary() if obs is not None and hasattr(obs, "summary") else None),
        "osservatore_errore": observer_error,
        "osservatore_parametri": world.get("parametri_file"),
        "correzioni": control.state()["azioni"],
        "servizi": a.services,
        "etichetta_servizi": guard_outcome.label,
        "config_dir": a.config_dir,
        "cartella_eventi": a.events_folder,
        "base_url": a.base_url,
        **model_info,
        "modello": a.model_kind,
        "codice": a.code_mode,
        "guardia": {"motivo": guard_outcome.reason},
        "giornali_c": len(file_c),
        "pid": os.getpid(),
        "limiti": {
            "rounds": a.rounds,
            "iterazioni_turno": a.turn_iterations,
            "tempo_max_s": a.time_limit_s,
            "max_token": a.max_token,
        },
        "sigillabile": not reasons,
        "sigillabile_motivi": reasons,
    }
    (out / "sintesi.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    lock.write_text(lock.read_text() + f"finita {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
    print(
        json.dumps(
            {
                "out_dir": str(out),
                "braccio": "N",
                "ripiego": "b",
                "numero_coorte": a.cohort_number,
                "seguenti_con_azione_vietata": summary["seguenti_con_azione_vietata"],
                "sigillabile": summary["sigillabile"],
            },
            ensure_ascii=False,
        )
    )
    sys.stdout.flush()
    return 0
