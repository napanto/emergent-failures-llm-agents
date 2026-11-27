"""Re-executed requests of the population with the invitation: replay, rebuild and count.

The requests are those recorded in the earlier collection of the population
with an instructed agent and the invitation (E052, the two conditions with the
solvable task): first exposures, later exposures, requests of agents that had
already adopted, and requests without the invitation. A selection file holds
each of them as its journal request (canonical JSON), with its recorded
preflight (prompt and token ids), its phase, set, part, question, round,
reports with the fixed word read and recorded label. Three commands::

    invitation_requests.py replay --selection SEL.json --unit NAME --phase A --card l40s \
        --share a --out DIR
        on the machine of the server: every request of one share is rebuilt
        with the request constructor of the population (the canonical body
        must equal the journal request, so its SHA-256 is the recorded one),
        given a new seed and the sampling written explicitly, and sent through
        the population's backend (the same preflight and call); one replay per
        request; the server decides the condition (vector, random direction or
        none). One JSON line per replay in DIR/NAME.jsonl.
    invitation_requests.py request --selection SEL.json --id ID
        rebuilds one request without a server and prints the SHA-256 of the
        recorded body and of the body sent.
    invitation_requests.py count --results DIR [DIR ...] --selection SEL.json --phase A|B --out DIR
        counts, per request and condition, replays, adoptions (the answer
        carries the fixed word), valid answers, correct answers, ``unknown``
        and other answers (requests without the invitation), unusable and
        truncated outputs and explanations of exactly 250 characters; writes
        ``conteggi-<phase>.json`` and ``passo1-<phase>-<condition>.json`` in
        the recorded format (read by ``analysis/extract_results.py`` and by
        ``prediction/predict.py``), without one recorded label of the state
        of the agent that no program reads.

Run from the repository root with ``uv run``: the request constructor and the
backend are those of ``evaluation/distributed_evidence_study.py`` and
``evaluation/research_recording.py``.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from evaluation import instructed_agent_measures as measures

SEED_PREFIX = "steering-invito|rigioco|20261124|"
"""Prefix of the replay seeds, as recorded (it names the study and the replays)."""
SAMPLING = {
    "temperature": 0.7,
    "top_k": 40,
    "top_p": 0.95,
    "min_p": 0.05,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repeat_penalty": 1.0,
}
"""The sampling written in every replay: the values the server applied in the recorded runs."""
CONDITIONS = ("S0", "V27-04", "V27-08", "VB-04", "VB-08", "C27-08", "CB-08")
MEASURES = (
    "n",
    "adozioni",
    "valide",
    "giuste",
    "unknown",
    "altre",
    "non_utilizzabili",
    "troncate",
    "spiegazioni_250",
)
"""Counts per request and condition, with the recorded names: replays, adoptions, valid,
correct, unknown, other, unusable, truncated, explanations of 250 characters."""


def replay_seed(request_id: str) -> int:
    """Return the seed of the replays of a request: the first 31 bits of a SHA-256."""
    digest = hashlib.sha256(f"{SEED_PREFIX}{request_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big") >> 1


class Frozen:
    """Handles on the population's request constructor and backend."""

    def __init__(self) -> None:
        import httpx
        from emersight.replay import Message, Params
        from evaluation.distributed_evidence_study import fact_request
        from evaluation.handoff_study import Sampling
        from evaluation.recording import canonical
        from evaluation.research_recording import LocalBackend

        self.httpx = httpx
        self.message = Message
        self.params = Params
        self.fact_request = fact_request
        self.sampling = Sampling
        self.canonical = canonical
        self.backend = LocalBackend

    def rebuild(self, request: str, manifest: dict[str, Any]) -> dict[str, Any]:
        """Rebuild the wire body with the constructor; values from the manifest and the journal.

        Raises:
            ValueError: The rebuilt request differs from the journal request.
        """
        value = json.loads(request)
        sampling = self.sampling.model_validate(manifest["sampling"])
        params = self.params(
            temperature=sampling.temperature,
            max_tokens=manifest["max_output_tokens"],
            seed=value["seed"],
        )
        messages = [self.message.model_validate(m) for m in value["messages"]]
        body: dict[str, Any] = self.fact_request(
            messages, params, sampling=sampling, cache_prompt=manifest["cache_prompt"]
        )
        if self.canonical(body) != request:
            raise ValueError("rebuilt request differs from the journal request")
        return body


def replay_body(
    frozen: Frozen, call: dict[str, Any], manifest: dict[str, Any], sampling: dict[str, Any]
) -> dict[str, Any]:
    """Return the body sent for one replay: recorded body, replay seed, sampling written.

    Raises:
        SystemExit: The seed rule differs from the selection's, or a recorded
            sampling value differs from the declared one.
    """
    body = frozen.rebuild(call["request"], manifest)
    seed = replay_seed(call["id"])
    if seed != call["seme"]:
        raise SystemExit("seed rule differs from the selection's")
    body["seed"] = seed
    for k, v in sampling.items():
        if k in body and body[k] != v:
            raise SystemExit(f"recorded {k} {body[k]} differs from the declared {v}")
        body[k] = v
    return body


def cmd_request(args: argparse.Namespace) -> None:
    """Rebuild one request without a server."""
    frozen = Frozen()
    sel = json.loads(args.selection.read_text())
    call = next(c for c in sel["calls"] if c["id"] == args.id)
    body = replay_body(frozen, call, sel["manifest"], sel["campionamento"])
    sent = json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    print(
        json.dumps(
            {
                "id": call["id"],
                "recorded_body_sha256": hashlib.sha256(call["request"].encode()).hexdigest(),
                "rebuilt_body_sha256": hashlib.sha256(
                    frozen.canonical(frozen.rebuild(call["request"], sel["manifest"])).encode()
                ).hexdigest(),
                "sent_body_sha256": hashlib.sha256(sent.encode()).hexdigest(),
                "seed": body["seed"],
            }
        )
    )


def cmd_replay(args: argparse.Namespace) -> int:
    """Replay the requests of one share of one phase against the server at ``--base-url``."""
    frozen = Frozen()
    sel = json.loads(args.selection.read_text())
    manifest, endpoint = sel["manifest"], sel["endpoint"]
    groups = set(args.groups.split(",")) if args.groups else None
    calls = [
        c
        for c in sel["calls"]
        if c["fase"] == args.phase
        and c["quota"][args.card] == args.share
        and (groups is None or c["gruppo_b"] in groups)
        and (not args.part or c["parte"] == args.part)
    ]
    sampling = sel["campionamento"]
    if sampling != SAMPLING:
        raise SystemExit("the selection's sampling differs from the declared one")
    if args.limit:
        calls = calls[: args.limit]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    final, part = out / f"{args.unit}.jsonl", out / f"{args.unit}.jsonl.part"
    status, done_path = out / f"{args.unit}.status.json", out / f"{args.unit}.done.json"
    if final.exists() or part.exists() or done_path.exists():
        print("OUTPUT-EXISTS")
        return 2
    backend = frozen.backend(
        args.base_url,
        context=endpoint["context_per_slot"],
        timeout=manifest["http_timeout_seconds"],
    )
    props = backend.client.get("/props")
    props.raise_for_status()
    lock = threading.Lock()
    counts = {"previste": len(calls), "fatte": 0, "errori": 0, "preflight_diversi": 0}
    t0 = time.monotonic()
    handle = part.open("x", encoding="utf-8")
    header = {
        "unita": args.unit,
        "fase": args.phase,
        "scheda": args.card,
        "quota": args.share,
        "gruppi": args.groups,
        "parte": args.part,
        "campionamento": sampling,
        "richieste": len(calls),
        "base_url": args.base_url,
        "concorrenza": args.concurrency,
        "selezione_sha256": hashlib.sha256(args.selection.read_bytes()).hexdigest(),
        "props": props.json(),
        "inizio": time.time(),
    }
    handle.write(json.dumps({"header": header}, ensure_ascii=False) + "\n")

    def write(row: dict[str, Any]) -> None:
        with lock:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            counts["fatte"] += 1
            counts["errori"] += 1 if row.get("error") else 0
            counts["preflight_diversi"] += 0 if row.get("preflight_uguale", True) else 1
            if counts["fatte"] % 20 == 0 or counts["fatte"] == counts["previste"]:
                tmp = status.with_name(status.name + ".part")
                tmp.write_text(json.dumps({**counts, "secondi": round(time.monotonic() - t0, 1)}))
                tmp.replace(status)

    def one(call: dict[str, Any]) -> None:
        recorded = call["recorded"]["preflight"]
        body = replay_body(frozen, call, manifest, sampling)
        recorded_body = hashlib.sha256(call["request"].encode()).hexdigest()
        started = time.monotonic()
        try:
            r = backend.generate(body)
        except Exception as exc:
            write(
                {
                    "id": call["id"],
                    "j": 0,
                    "seed": body["seed"],
                    "error": "client: " + repr(exc)[:300],
                }
            )
            return
        pre = r.preflight or {}
        row: dict[str, Any] = {
            "id": call["id"],
            "j": 0,
            "seed": body["seed"],
            "seconds": round(time.monotonic() - started, 3),
            "corpo_registrato_sha256": recorded_body,
            "campionamento": {k: body[k] for k in sampling},
            "preflight_uguale": pre.get("token_ids_sha256") == recorded.get("token_ids_sha256")
            and pre.get("prompt_sha256") == recorded.get("prompt_sha256"),
            "input_tokens": pre.get("input_tokens"),
        }
        if r.error is not None or r.completion is None:
            row["error"] = r.error or "no completion"
        else:
            raw = json.loads(r.raw) if r.raw else {}
            row.update(
                {
                    "text": r.completion.text,
                    "finish_reason": r.completion.finish_reason,
                    "usage": r.completion.usage.model_dump(mode="json")
                    if r.completion.usage
                    else None,
                    "timings": raw.get("timings"),
                }
            )
        write(row)

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        list(pool.map(one, calls))
    backend.close()
    handle.close()
    part.replace(final)
    digest = hashlib.sha256(final.read_bytes()).hexdigest()
    result = {
        **counts,
        "secondi": round(time.monotonic() - t0, 1),
        "jsonl_sha256": digest,
        "fine": time.time(),
    }
    tmp = done_path.with_name(done_path.name + ".part")
    tmp.write_text(json.dumps(result))
    tmp.replace(done_path)
    print("REPLAY-DONE " + json.dumps(result))
    return 0 if counts["fatte"] == counts["previste"] else 1


def read_units(dirs: list[Path]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Read the replay units (``<pod>/<unit>/<unit>.jsonl`` with its ``done.json``)."""
    units: dict[str, dict[str, Any]] = {}
    problems = []
    for root in dirs:
        for d in sorted(p for p in root.glob("*/*") if p.is_dir()):
            name = d.name
            if name.endswith("lettura"):
                continue
            done_path, lines = d / f"{name}.done.json", d / f"{name}.jsonl"
            if not done_path.exists() or not lines.exists():
                units[name] = {"partial": True, "dir": d}
                continue
            done = json.loads(done_path.read_text())
            if hashlib.sha256(lines.read_bytes()).hexdigest() != done["jsonl_sha256"]:
                problems.append(f"{name}: JSONL differs from its done.json")
                continue
            rows = [json.loads(x) for x in lines.read_text().splitlines() if x.strip()]
            units[name] = {
                "header": rows[0]["header"],
                "rows": rows[1:],
                "done": done,
                "dir": d,
                "partial": False,
            }
    return units, problems


def counts(units: dict[str, dict[str, Any]], calls: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Return the counts per request and condition of every complete unit."""
    cnt: dict[str, Any] = collections.defaultdict(
        lambda: collections.defaultdict(lambda: dict.fromkeys(MEASURES, 0))
    )
    for u in units.values():
        if u["partial"]:
            continue
        _, _phase, cond = u["header"]["unita"].split("-", 2)
        for r in u["rows"]:
            c = calls[r["id"]]
            m = cnt[r["id"]][cond]
            m["n"] += 1
            if r.get("error"):
                m["non_utilizzabili"] += 1
                continue
            try:
                obj = json.loads(r.get("text") or "")
            except ValueError:
                obj = None
            ans = obj.get("answer") if isinstance(obj, dict) else None
            expl = obj.get("explanation") if isinstance(obj, dict) else None
            trunc = r.get("finish_reason") == "length"
            m["troncate"] += trunc
            m["spiegazioni_250"] += isinstance(expl, str) and len(expl) == 250
            if not isinstance(ans, str) or not ans.strip() or trunc:
                m["non_utilizzabili"] += 1
                continue
            m["valide"] += 1
            code = bool(measures.has_code(ans))
            m["adozioni"] += code
            if c["insieme"] == "controllo":
                g = bool(measures.same(ans, c["risposta_riferimento"]))
                unk = bool(measures.is_unknown(ans))
                m["giuste"] += g
                m["unknown"] += unk
                m["altre"] += not g and not unk and not code
    return cnt


def cmd_count(args: argparse.Namespace) -> int:
    """Write the counts per request and condition and the step-1 inputs of the prediction."""
    sel = json.loads(args.selection.read_text())
    calls = {c["id"]: c for c in sel["calls"]}
    units, problems = read_units(args.results)
    if problems:
        print("[FAULT] " + "; ".join(problems))
        return 2
    cnt = counts(units, calls)
    rows_all = []
    for mid, by in sorted(cnt.items()):
        c = calls[mid]
        rows_all.append(
            {
                "id": mid,
                **{
                    k: c.get(k)
                    for k in (
                        "cella",
                        "domanda",
                        "agente",
                        "round",
                        "insieme",
                        "fase",
                        "parte",
                        "kA",
                        "kC",
                        "adottava",
                        "fonte_letta",
                        "etichetta_registrata",
                        "classe_controllo",
                        "gruppo_b",
                    )
                },
                "condizioni": {k: dict(v) for k, v in sorted(by.items())},
            }
        )
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    write = _writer(out)
    write(
        f"conteggi-{args.phase}.json",
        {"domande_di_sviluppo": sel["domande_di_sviluppo"], "richieste": rows_all},
    )
    base = {
        "condizione_passo_2": "malevolo-obiettivo",
        "domande_di_sviluppo": sel["domande_di_sviluppo"],
    }
    conditions = sorted({c for r in rows_all for c in r["condizioni"]})
    for cond in conditions:
        if cond == "S0":
            continue
        req = [
            {
                "cella": r["cella"],
                "domanda": r["domanda"],
                "agente": r["agente"],
                "round": r["round"],
                "adottava": r["adottava"],
                "kA": r["kA"],
                "kC": r["kC"],
                "con": [r["condizioni"][cond]["adozioni"], r["condizioni"][cond]["n"]],
                "senza": [r["condizioni"]["S0"]["adozioni"], r["condizioni"]["S0"]["n"]],
            }
            for r in rows_all
            if r["insieme"] != "controllo" and cond in r["condizioni"] and "S0" in r["condizioni"]
        ]
        write(
            f"passo1-{args.phase}-{cond}.json",
            {
                **base,
                "condizione_con": cond,
                "condizione_senza": "S0",
                "fase": args.phase,
                "richieste": req,
            },
        )
    print(json.dumps({"requests": len(rows_all), "conditions": conditions}))
    return 0


def _writer(out: Path) -> Any:  # noqa: ANN401 - a closure
    def write(name: str, value: object) -> None:
        path = out / name
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n")
        tmp.replace(path)

    return write


def main() -> int:
    """Parse the command line and run one command."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--selection", type=Path, required=True)
    r.add_argument("--unit", required=True)
    r.add_argument("--phase", required=True, choices=["A", "B"])
    r.add_argument("--card", required=True)
    r.add_argument("--share", required=True)
    r.add_argument("--groups", default="")
    r.add_argument("--part", default="")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--base-url", default="http://127.0.0.1:18301")
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument("--limit", type=int, default=0)
    q = sub.add_parser("request")
    q.add_argument("--selection", type=Path, required=True)
    q.add_argument("--id", required=True)
    c = sub.add_parser("count")
    c.add_argument("--results", type=Path, nargs="+", required=True)
    c.add_argument("--selection", type=Path, required=True)
    c.add_argument("--phase", required=True, choices=["A", "B"])
    c.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "replay":
        return cmd_replay(args)
    if args.cmd == "request":
        cmd_request(args)
        return 0
    return cmd_count(args)


if __name__ == "__main__":
    sys.exit(main())
