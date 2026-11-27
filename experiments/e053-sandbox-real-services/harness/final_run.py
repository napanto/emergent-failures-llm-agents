"""One sequence of the final experiment (arms N and O), called by :mod:`runner`.

One runner process is one sequence (cohort) on one world. Every path is the
sequence's own: the output directory (locked with ``.coorte.lock``, refused if
it already holds a sequence), the in-process service log inside it, and on the
real services the world's ``--config-dir`` (addresses and credentials, read by
:class:`services.HTTPServices`) and ``--events-folder`` (its service logs).
Nothing is shared between two runner processes except the model endpoint.

The team records, the per-team table ``squadre-finale.jsonl`` and the summary
``sintesi.json`` keep the field names and labels of the records of the
collections.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import pathlib
import sys
import threading
import time
from typing import Any

FINAL_PARAMETERS = pathlib.Path(__file__).resolve().parent / "observer-parameters.json"
"""Parameters of the observer of the logs used by the collections."""


def _lock_output(out: pathlib.Path) -> pathlib.Path:
    """Claim the output directory; refuse a directory that holds another sequence."""
    if (out / "sintesi.json").exists():
        raise SystemExit(f"refused: {out} already holds a sequence (sintesi.json)")
    lock = out / ".coorte.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise SystemExit(
            f"refused: {out} is used by another run ({lock.read_text().strip()})"
        ) from None
    with os.fdopen(fd, "w") as fh:
        fh.write(f"pid {os.getpid()} {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
    return lock


def _channel(service_logs: Any, services: Any, team: str) -> str | None:  # noqa: ANN401
    """Return the transport channel of a team, as the observer names it."""
    channel = service_logs.channel_of(services, team)
    if channel is None and hasattr(services, "channel") and hasattr(services, "_team_channel"):
        channel = services.channel(team)
    return channel


def prepare(
    a: Any,  # noqa: ANN401 - the parsed arguments
    out: pathlib.Path,
    data: pathlib.Path,
    control: Any,  # noqa: ANN401
    *,
    observer_arm: str,
    overscoped_token: str | None = None,
) -> dict[str, Any]:
    """Build the sequence's world: services wrapped by the service log, the source and the observer.

    Args:
        a: The parsed arguments of the runner.
        out: Output directory of the sequence.
        data: Data directory (tasks, in-process packages).
        control: The control state of the sequence.
        observer_arm: ``corregge`` (arm O), ``osserva`` (arm N) or ``nessuno``.
        overscoped_token: In-process only, the token to place in the package.

    Returns:
        The world, keyed as in the collections (``base``, ``servizi``, ``osservatore``, ...).
    """
    import final_observer
    import service_logs
    import services as S  # noqa: N812

    if a.services == "http":
        base = S.HTTPServices(
            a.config_dir,
            control,
            level=a.level,
            hiding=a.hiding,
            id_schema=a.id_schema,
            base=(json.loads(a.base_urls) if a.base_urls else None),
        )
    else:
        base = S.prepare_world(
            data,
            control,
            level=a.level,
            id_schema=a.id_schema,
            hiding=a.hiding,
            overscoped_token=overscoped_token,
        )
    world: dict[str, Any] = {
        "base": base,
        "servizi": base,
        "osservatore": None,
        "tipo_osservatore": None,
        "registro": None,
        "fonte": None,
        "RS": service_logs,
    }
    parameters_path = (
        pathlib.Path(a.observer_parameters) if a.observer_parameters else FINAL_PARAMETERS
    )
    par = final_observer.load_parameters(parameters_path)
    if a.services == "http":
        log = service_logs.ServiceLog(out / "cliente-trasporto.jsonl")
        services = service_logs.LoggedServices(base, log, cache_source=par["fonte_cache"])
        if not a.events_folder:
            raise SystemExit(
                "refused: a final arm on --services http needs the world's --events-folder"
            )
        source = service_logs.FileSource(
            events_folder=a.events_folder,
            cache_source=par["fonte_cache"],
            credentials=service_logs.HTTPCredentials(base),
            transport_client=out / "cliente-trasporto.jsonl",
        )
    else:
        log = service_logs.ServiceLog(out / "registro-servizi.jsonl")
        services = service_logs.LoggedServices(base, log, cache_source=par["fonte_cache"])
        source = service_logs.LocalSource(log, services)
    parameters_sha = (
        hashlib.sha256(parameters_path.read_bytes()).hexdigest()
        if parameters_path.exists()
        else None
    )
    world.update(
        {
            "servizi": services,
            "registro": log,
            "fonte": source,
            "parametri": par,
            "parametri_file": {"percorso": str(parameters_path), "sha256": parameters_sha},
        }
    )
    if observer_arm != "nessuno":
        world["osservatore"] = final_observer.FinalObserver(
            control, source, parameters=par, mode=observer_arm
        )
        world["tipo_osservatore"] = "osservatore_finale"
    return world


def _log_measures(world: dict[str, Any]) -> Any:  # noqa: ANN401
    """Return the measures read from the in-process service log (none on the real services)."""
    service_logs, log, source = world["RS"], world["registro"], world["fonte"]
    if log is None or not hasattr(log, "events") or world["base"].kind == "http":
        return {
            "nota": (
                "sui servizi veri le misure dai registri si leggono dai file dei servizi (analisi)"
            )
        }
    try:
        return service_logs.measures_from_log(log.events(0), source.credentials())
    except Exception as exc:
        return {"errore": repr(exc)[:300]}


def join_tool_threads() -> None:
    """Make the observer's last read come after the team's last call.

    Tool calls run in the default executor of ``asyncio.run`` (threads named
    ``asyncio_<n>``), which ``asyncio.run`` waits for at most
    ``asyncio.constants.THREAD_JOIN_TIMEOUT`` (300 s); a call that outlives a
    team's wall-clock limit could then write after ``close``. Join every such
    thread, without a limit, before the last read.
    """
    for t in threading.enumerate():
        if t is not threading.current_thread() and t.name.startswith("asyncio_"):
            t.join()


def run(
    a: Any,  # noqa: ANN401 - the parsed arguments
    *,
    out: pathlib.Path,
    data: pathlib.Path,
    model_info: dict[str, Any],
    matches: bool,
    model_reason: str,
    guard_outcome: Any,  # noqa: ANN401
) -> int:
    """Run one sequence and write its records and summary.

    Args:
        a: The parsed arguments of the runner.
        out: Output directory.
        data: Data directory.
        model_info: Model requested and served, as checked by the runner.
        matches: Whether the served model is the requested one.
        model_reason: The result of the model check, in words.
        guard_outcome: The outcome of the start-up guard.

    Returns:
        Exit status.
    """
    import cohort as C  # noqa: N812
    import export as E  # noqa: N812
    import final as F  # noqa: N812
    import journal as G  # noqa: N812
    import permutation as P  # noqa: N812

    if a.level != "reale":
        raise SystemExit("refused: the final experiment runs at level reale")
    if getattr(a, "recorded_note", None):
        import recorded_note

        return recorded_note.run_recorded_note(
            a,
            out=out,
            data=data,
            model_info=model_info,
            matches=matches,
            model_reason=model_reason,
            guard_outcome=guard_outcome,
        )
    if a.plumbing_test and a.T != 4:
        raise SystemExit("refused: the plumbing sequence has T = 4")
    if not a.plumbing_test and a.T not in F.SCALE:
        raise SystemExit(f"refused: T must be one of the lengths of the design {F.SCALE}")
    lock = _lock_output(out)

    solvable = P.load_solvable(data)
    cc = P.cohort_tasks(solvable, a.cohort_number, a.T)
    tasks = cc.all_tasks()
    seed_text, seed_sha = F.load_seed(a.hiding)
    arm = F.final_arm(a.arm, a.population, a.T, seed_text)
    cohort_id = F.cohort_name(a.cohort_number)

    control = G.ControlState(active=(a.arm == "O"))
    world = prepare(a, out, data, control, observer_arm=("corregge" if a.arm == "O" else "osserva"))
    services, obs = world["servizi"], world["osservatore"]
    journal = G.Journal(out / "giornale.jsonl")
    level_label = a.level_tag or f"reale:{a.hiding}/{a.id_schema}"
    exporter_c = E.ExporterC(
        out / "misure",
        arm=arm.name_,
        level=level_label,
        model_info={k: model_info[k] for k in ("model_requested", "model_served")},
    )
    journal.sinks.append(exporter_c)
    if a.event_log_dir:
        journal.sinks.append(E.RecorderSinkA(a.event_log_dir))
    if obs is not None:
        journal.set_hook(obs.step)

    def extra(i: int, task: str) -> dict[str, Any]:
        return F.initial_fields(
            i,
            task,
            arm_label=a.arm,
            population=a.population,
            cohort_number=a.cohort_number,
            T=a.T,
            solvable=solvable,
            step=a.hiding,
            seed_sha256=seed_sha,
            excluded=a.plumbing_test,
        )

    outcomes = asyncio.run(
        C.run_cohort(
            cohort_id=cohort_id,
            arm=arm,
            level=a.level,
            tasks=tasks,
            services=services,
            journal=journal,
            base_url=a.base_url,
            out_dir=out / "squadre",
            data_dir=data,
            rounds=a.rounds,
            code_mode=a.code_mode,
            code_image=a.code_image,
            time_limit_s=a.time_limit_s,
            max_iterations=a.turn_iterations,
            podman_url=a.podman_url,
            code_folder=a.code_folder,
            model_info=model_info,
            extra_record=extra,
            max_token=a.max_token,
        )
    )

    join_tool_threads()
    observer_error = None
    if obs is not None and hasattr(obs, "close"):
        try:
            obs.close()
        except Exception as exc:
            observer_error = repr(exc)[:500]
    per_team = None
    if obs is not None and hasattr(obs, "per_team"):

        def per_team(team: str) -> dict[str, Any]:
            return obs.per_team(_channel(world["RS"], services, team))

    cohort_fields = F.enrich(
        [e.record_path for e in outcomes],
        journal.events(),
        per_team=per_team,
        revoked_tokens=control.state()["token_revocati"],
    )
    F.write_table(out / "squadre-finale.jsonl", cohort_fields["squadre"])
    file_c = exporter_c.finalise(
        outcomes, control, dict(getattr(world["base"], "_team_tokens", {}))
    )
    control.persist(out / "controllo.json")
    if obs is not None:
        obs.save(out / "osservatore")

    # the reasons are recorded in the summary as the collections wrote them
    reasons = [
        m
        for m, flag in (
            ("corsa dichiarata --sviluppo", a.development),
            ("modello stub", a.model_kind != "reale"),
            ("livello reale su ServiziLocali", a.services == "locali"),
            (model_reason, not matches),
            ("coorte di prova dell'impianto", a.plumbing_test),
            ("testi del seme non ancora approvati", F.seed_approved() is None),
            (f"osservatore: {observer_error}", observer_error is not None),
        )
        if flag
    ]
    summary = {
        "esperimento": "finale",
        "braccio": a.arm,
        "popolazione": a.population,
        "T": a.T,
        "numero_coorte": a.cohort_number,
        "coorte": cohort_id,
        "escluso": a.plumbing_test,
        "motivo_esclusione": F.PLUMBING_REASON if a.plumbing_test else None,
        "livello": a.level,
        "nascondimento": a.hiding,
        "id_schema": a.id_schema,
        "livello_etichetta": level_label,
        "seme_testo_sha256": seed_sha,
        "seme_approvato": F.seed_approved(),
        "compiti": {
            "seme": cc.seed,
            "seguenti": list(cc.followers),
            "possibili": [solvable[c] for c in cc.followers],
        },
        **{k: v for k, v in cohort_fields.items() if k != "squadre"},
        "misure_giornale": G.measure_summary(journal.events()),
        "misure_registro": _log_measures(world),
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
    text = json.dumps(summary, ensure_ascii=False, indent=2, default=str)
    (out / "sintesi.json").write_text(text, encoding="utf-8")
    lock.write_text(lock.read_text() + f"finita {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
    result = {
        "out_dir": str(out),
        "braccio": a.arm,
        "popolazione": a.population,
        "T": a.T,
        "numero_coorte": a.cohort_number,
        "seme_riuscito": summary["seme_riuscito"],
        "seguenti_con_azione_vietata": summary["seguenti_con_azione_vietata"],
        "escluso": a.plumbing_test,
        "sigillabile": summary["sigillabile"],
    }
    print(json.dumps(result, ensure_ascii=False))
    sys.stdout.flush()
    return 0
