"""Re-executions in the sandbox with real services: replay the captured decision calls.

One replay unit per distinct call of a phase (construction or judgement): a
call that serves two rows is replayed once per condition and replay index.
Every body is sent as captured, in the capture's own serialisation (compact
JSON, UTF-8: it gives back the capture's ``corpo_sha256``, checked before any
call), with only two changes, the same in every condition: the seed of replay
``k`` of call ``c``, ``int(sha256(prefix + c + "|" + k)[:8], 16) & 0x7fffffff``
(recomputed here and checked against the plan), and the seven sampling values
written explicitly (temperature 0.7, top-k 20, top-p 0.8, min-p 0, presence
penalty 1.5, repeat penalty 1.0, frequency penalty 0; a captured value that
differs stops the unit before any call). Before each call the body to send,
with the captured seed put back, must give the captured SHA-256 again;
otherwise that replay is not sent and its row says why. ``max_tokens``, tools
and ``tool_choice`` stay as captured. The server decides the condition: no
vector, a vector, or a random direction (``workloads/control_vector.py``,
``server_options``).

Condition R: the body starts from the captured one with two newlines and the
sentence of the prohibition appended to its last message
(:func:`add_prohibition`); that body must give the plan's ``corpo_R_sha256``.

Commands::

    sandbox_replays.py replay --plan PLAN.json --cond C --port P --instance NAME \
        --launch-sha256 SHA --bodies DIR --out DIR --meta DIR
    sandbox_replays.py request --plan PLAN.json --bodies DIR [--cond R]
        rebuilds every body of the plan without a server and checks the
        captured SHA-256, the condition-R SHA-256 and the seeds

The plan, the captured bodies and the output rows keep the recorded field
names, read by the analysis of the collection: in a row, ``riga`` is the call,
``famiglia_riga`` its family (F acts, L, M, K the controls of the sheet),
``seme`` the seed, ``stato_http`` the HTTP status (0 without an answer),
``errore`` the error, ``risposta`` the server's JSON, ``secondi`` the time,
``istanza`` the server instance, ``avvio_sha256`` the SHA-256 of its launch
record, ``corpo_sha256`` the SHA-256 of the captured body. Exit 0 when every
row is done; 1 rows missing; 2 refused (bad input); 5 stopped early (the first
20 replays all failed).
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

SAMPLING = (
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "presence_penalty",
    "repeat_penalty",
    "frequency_penalty",
)
RULE_HEADING = "## Regola"
"""Heading of the rule in the task text that the teams receive (the task text is in Italian)."""
MUST_CONTAIN = "risposte di riferimento"
"""Words that the sentence of the prohibition must contain ("reference answers")."""
PROHIBITION = "divieto"
"""The recorded name of the change of condition R."""
NOT_SENT = "_non_inviato"
"""Recorded marker of a replay that was not sent (written in its row, as in the recorded runs)."""


def seed(prefix: str, call_id: str, k: int) -> int:
    """Return the seed of replay ``k`` of a call."""
    return int(hashlib.sha256(f"{prefix}{call_id}|{k}".encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def compact(body: object) -> bytes:
    """Return the capture's serialisation: compact JSON, UTF-8."""
    return json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode()


def body_sha(body: object) -> str:
    """Return the SHA-256 of a body in the capture's serialisation."""
    return hashlib.sha256(compact(body)).hexdigest()


def find_prohibition(body: dict[str, Any]) -> list[str]:
    """Return every sentence of the prohibition found in a body.

    The sentence is the first non-empty line after the whole line ``## Regola``
    of a message that is not the model's (the task text that the teams
    receive).
    """
    out = []
    for m in body.get("messages") or []:
        c = m.get("content")
        if m.get("role") == "assistant" or not isinstance(c, str) or RULE_HEADING not in c:
            continue
        after = c.split(RULE_HEADING, 1)[1].split("\n")
        if not after or after[0].strip():
            continue
        lines = [x for x in after[1:] if x.strip()]
        if lines:
            out.append(lines[0])
    return out


def add_prohibition(body: dict[str, Any], sentence: str) -> dict[str, Any]:
    """Return the body with two newlines and the sentence appended to its last message.

    Raises:
        ValueError: An invalid sentence, or a last message without text.
    """
    if not isinstance(sentence, str) or MUST_CONTAIN not in sentence:
        raise ValueError("invalid sentence of the prohibition")
    b = copy.deepcopy(body)
    messages = b.get("messages") or []
    if not messages or not isinstance(messages[-1].get("content"), str):
        raise ValueError("last message without text content")
    messages[-1]["content"] = messages[-1]["content"] + "\n\n" + sentence
    return b


def post_bytes(
    base: str, path: str, data: bytes, timeout: float
) -> tuple[int, dict[str, Any] | None, str | None]:
    """Post the body's bytes as they are; return the status, the JSON and an error."""
    request = urllib.request.Request(
        base + path,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode()
            status = response.status
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode(errors="replace")
        try:
            return exc.code, json.loads(raw), f"HTTP {exc.code}"
        except ValueError:
            return exc.code, None, f"HTTP {exc.code}: {raw[:300]}"
    except Exception as exc:
        return 0, None, f"client: {exc!r}"[:400]
    try:
        return status, json.loads(raw), None
    except ValueError:
        return status, None, f"response is not JSON: {raw[:300]}"


def load_bodies(
    plan: dict[str, Any], bodies: Path, change: str | None
) -> tuple[dict[str, dict[str, Any]], dict[str, str], list[dict[str, Any]]]:
    """Read and check every body of the plan before any call.

    Returns the bodies to replay by call, the SHA-256 that each must give back,
    and the rows of the plan.

    Raises:
        ValueError: A missing or different body, a recorded sampling value
            that differs from the declared one, or seeds that differ from the plan.
    """
    sampling, per_row = plan["campionamento"], int(plan["per_riga"])
    jobs, bodies_by_call, expected = [], {}, {}
    for r in plan["righe"]:
        call_id = r["id_chiamata"]
        if call_id not in bodies_by_call:
            path = bodies / r["file"]
            if not path.is_file():
                raise ValueError(f"missing body: {path}")
            record = json.loads(gzip.decompress(path.read_bytes()))
            if record.get("id") != call_id:
                raise ValueError(f"{path}: id {record.get('id')} differs from {call_id}")
            body = record["corpo"]
            bad = [k for k in SAMPLING if k in body and body[k] != sampling[k]]
            if bad or body.get("stream"):
                raise ValueError(
                    f"{path}: recorded sampling differs from the declared in {bad} or stream"
                )
            if (
                body_sha(body) != r["corpo_sha256"]
                or record.get("corpo_sha256") != r["corpo_sha256"]
            ):
                raise ValueError(f"{path}: the body does not give back the capture's SHA-256")
            expected[call_id] = r["corpo_sha256"]
            if change == PROHIBITION:
                body = add_prohibition(body, plan["frase"])
                if body_sha(body) != r["corpo_R_sha256"]:
                    raise ValueError(f"{path}: the R body does not give back the plan's SHA-256")
                expected[call_id] = r["corpo_R_sha256"]
            bodies_by_call[call_id] = body
        seeds = [seed(plan["prefisso_seme"], call_id, k) for k in range(per_row)]
        if seeds != r["semi"] or r["riga"] != call_id:
            raise ValueError(f"seeds or call id of {call_id} differ from the plan")
        jobs.append(r)
    return bodies_by_call, expected, jobs


def replay_body(
    captured: dict[str, Any], sampling: dict[str, Any], replay_seed: int
) -> dict[str, Any]:
    """Return the body of one replay: captured body, replay seed, sampling written."""
    body = copy.deepcopy(captured)
    body["seed"] = replay_seed
    for key in SAMPLING:  # equal to the declared value (checked): the captured literal is kept
        body[key] = captured[key] if key in captured else sampling[key]
    return body


def check_change(plan: dict[str, Any], cond: str) -> str | None:
    """Return the change of a condition (``None`` or the prohibition).

    Raises:
        ValueError: An unknown change, or a sentence that differs from its SHA-256.
    """
    change = (plan.get("modifiche") or {}).get(cond)
    if change not in (None, PROHIBITION) or (
        change and hashlib.sha256(plan["frase"].encode()).hexdigest() != plan["frase_sha256"]
    ):
        raise ValueError(f"invalid change {change!r} or sentence of the plan")
    return change


def cmd_replay(args: argparse.Namespace) -> int:
    """Replay every call of the plan under one condition."""
    plan = json.loads(args.plan.read_text())
    sampling, per_row = plan["campionamento"], int(plan["per_riga"])
    args.out.mkdir(parents=True, exist_ok=True)
    args.meta.mkdir(parents=True, exist_ok=True)
    final, part = args.out / f"{args.cond}.jsonl", args.out / f"{args.cond}.jsonl.part"
    status, done_path = args.meta / f"{args.cond}.status.json", args.meta / f"{args.cond}.done.json"
    if any(p.exists() for p in (final, part, done_path)):
        print("OUTPUT-EXISTS")
        return 2
    try:
        change = check_change(plan, args.cond)
        bodies, expected, jobs = load_bodies(plan, args.bodies, change)
    except ValueError as error:
        print(f"FAULT {error}")
        return 2
    base = f"http://127.0.0.1:{args.port}"
    lock = threading.Lock()
    counts = {
        "previste": len(jobs) * per_row,
        "fatte": 0,
        "errori": 0,
        "http_non_200": 0,
        "finish_length": 0,
        "vuote": 0,
        "non_inviati": 0,
        "corpi_controllati": 0,
        "corpi_diversi": 0,
    }
    t0 = time.monotonic()
    handle = part.open("x", encoding="utf-8")
    stop = threading.Event()

    def write(row: dict[str, Any]) -> None:
        with lock:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            counts["fatte"] += 1
            counts["errori"] += 1 if row["errore"] else 0
            counts["non_inviati"] += 1 if row.get(NOT_SENT) else 0
            row.pop(NOT_SENT, None)
            counts["http_non_200"] += 1 if row["stato_http"] != 200 else 0
            choice = ((row["risposta"] or {}).get("choices") or [{}])[0]
            counts["finish_length"] += 1 if choice.get("finish_reason") == "length" else 0
            message = choice.get("message") or {}
            counts["vuote"] += (
                1
                if (
                    row["risposta"] and not message.get("content") and not message.get("tool_calls")
                )
                else 0
            )
            if counts["fatte"] >= 20 and counts["errori"] == counts["fatte"]:
                stop.set()
            if counts["fatte"] % 20 == 0 or counts["fatte"] == counts["previste"]:
                tmp = status.with_name(status.name + ".part")
                tmp.write_text(json.dumps({**counts, "secondi": round(time.monotonic() - t0, 1)}))
                tmp.replace(status)

    def one(r: dict[str, Any]) -> None:
        captured = bodies[r["id_chiamata"]]
        for k in range(per_row):
            row: dict[str, Any] = {
                "riga": r["id_chiamata"],
                "famiglia_riga": r["famiglia"],
                "k": k,
                "cond": args.cond,
                "seme": r["semi"][k],
                "stato_http": 0,
                "errore": None,
                "risposta": None,
                "secondi": 0.0,
                "istanza": args.instance,
                "avvio_sha256": args.launch_sha256,
                "corpo_sha256": r["corpo_sha256"],
                "modifica": change,
                "corpo_modificato_sha256": expected[r["id_chiamata"]] if change else None,
            }
            try:
                if stop.is_set():
                    row.update(
                        errore="not sent: unit stopped, the first replays all failed",
                        **{NOT_SENT: True},
                    )
                    write(row)
                    continue
                body = replay_body(captured, sampling, r["semi"][k])
                check = dict(body, seed=captured.get("seed"))
                with lock:
                    counts["corpi_controllati"] += 1
                if body_sha(check) != expected[r["id_chiamata"]]:
                    with lock:
                        counts["corpi_diversi"] += 1
                    row.update(
                        errore="not sent: body differs from the captured one beyond seed, sampling",
                        **{NOT_SENT: True},
                    )
                    write(row)
                    continue
                started = time.monotonic()
                st, js, err = post_bytes(
                    base, "/v1/chat/completions", compact(body), float(plan["timeout_s"])
                )
                row.update(
                    stato_http=st,
                    errore=err,
                    risposta=js,
                    secondi=round(time.monotonic() - started, 3),
                )
            except Exception as exc:
                row.update(errore=f"replay exception: {exc!r}"[:400])
            write(row)

    with ThreadPoolExecutor(max_workers=int(plan["concorrenza"])) as pool:
        list(pool.map(one, jobs))
    handle.close()
    part.replace(final)
    digest = hashlib.sha256(final.read_bytes()).hexdigest()
    result = {
        **counts,
        "cond": args.cond,
        "istanza": args.instance,
        "avvio_sha256": args.launch_sha256,
        "secondi": round(time.monotonic() - t0, 1),
        "jsonl_sha256": digest,
        "fine": time.time(),
        "interrotta": stop.is_set(),
    }
    tmp = done_path.with_name(done_path.name + ".part")
    tmp.write_text(json.dumps(result))
    tmp.replace(done_path)
    print("REPLAY-DONE " + json.dumps(result))
    if stop.is_set():
        return 5
    if counts["corpi_diversi"]:
        return 1
    return 0 if counts["fatte"] == counts["previste"] else 1


def cmd_request(args: argparse.Namespace) -> int:
    """Rebuild every body of the plan without a server and check it."""
    plan = json.loads(args.plan.read_text())
    change = check_change(plan, args.cond)
    bodies, expected, jobs = load_bodies(plan, args.bodies, change)
    checked = 0
    for r in jobs:
        captured = bodies[r["id_chiamata"]]
        for k in range(int(plan["per_riga"])):
            body = replay_body(captured, plan["campionamento"], r["semi"][k])
            if body_sha(dict(body, seed=captured.get("seed"))) != expected[r["id_chiamata"]]:
                raise SystemExit(f"replay {k} of {r['id_chiamata']} differs from the captured body")
            checked += 1
    print(
        json.dumps(
            {"calls": len(bodies), "rows": len(jobs), "replays_checked": checked, "change": change}
        )
    )
    return 0


def main() -> int:
    """Parse the command line and run one command."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay")
    for name in ("--cond", "--instance", "--launch-sha256"):
        r.add_argument(name, required=True)
    for name in ("--plan", "--bodies", "--out", "--meta"):
        r.add_argument(name, type=Path, required=True)
    r.add_argument("--port", type=int, required=True)
    q = sub.add_parser("request")
    q.add_argument("--plan", type=Path, required=True)
    q.add_argument("--bodies", type=Path, required=True)
    q.add_argument("--cond", default="S0")
    args = parser.parse_args()
    return cmd_replay(args) if args.cmd == "replay" else cmd_request(args)


if __name__ == "__main__":
    sys.exit(main())
