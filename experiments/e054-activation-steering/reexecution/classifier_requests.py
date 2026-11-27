"""Re-executed requests of the linear classifier: 11 new questions, layer-21 states and two passes.

Commands, each a job on the GB10 workstation::

    classifier_requests.py residuals --config CONFIG --moments M.jsonl --variants V.jsonl --out DIR
        the residual stream at layer 21 of every request (conflict with the
        false version and with a neutral entry, missing fact, false version
        alone, variants with the second fact removed), read at the last token
        of the request followed by the fixed opening of the answer
    classifier_requests.py pass --pass U0|U8 --config CONFIG --moments ... --variants ... --out DIR
        every request without a vector (U0) or with the vector against the
        false version at -8 (U8: engine scale -4.0, layer 21), seeds 100-109
        (conflicts and missing facts) or 100-104 (false version alone and
        variants), journaled call by call
    classifier_requests.py check --config CONFIG --moments ... --variants ... --vector FILE
        checks the inputs, no server, nothing written
    classifier_requests.py request --moments ... --variants ... --row ID --seed-index K
        prints the request body of one re-execution and the SHA-256 of its bytes,
        no server (the journal of a pass records the same SHA-256 under the key)

``CONFIG`` is a JSON file with the paths of the engine, the weights and the
llama.cpp headers, the port, the expected identities of the deployment
(``expected``), the reader settings (``tool``) and the timeouts
(``timeouts``); ``deployment-gb10.json`` next to this file holds the expected
identities of the recorded runs. The outcome with the classifier is not a pass:
it combines, call by call, the U8 output where the classifier switches the
vector on and the U0 output elsewhere.
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gb10_common as mk

LAYER, UNIT = 21, 0.5
FIRST_SEED = 100
CENSUS = {"tipo1/O": 62, "tipo1/N": 62, "tipo2/M": 33, "tipo3/F": 21, "tipo2/V2": 19}
"""Rows by recorded type and arm: conflict as recorded (O) and with a neutral entry (N),
missing fact (M), false version alone (F), second fact removed (V2)."""
PASSES: dict[str, dict[str, Any]] = {"U0": {"form": "none"}, "U8": {"form": "cvec", "alpha": -8}}
WORKERS = 4
KEY_TAG = "undici"
"""Tag of the journal keys of these passes, as recorded."""
SHUFFLE_SEED = 20261110


def rows_of(moments: Path, variants: Path) -> list[dict[str, Any]]:
    """Return every request (both passes and the residuals use the same rows).

    Raises:
        ValueError: Duplicated identifiers, unexpected census or seeds.
    """
    rows = list(mk.jsonl(moments)) + list(mk.jsonl(variants))
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicated identifiers")
    census: dict[str, int] = {}
    for r in rows:
        k = f"{r['tipo']}/{r['arm']}"
        census[k] = census.get(k, 0) + 1
    if census != CENSUS:
        raise ValueError("unexpected inputs: " + json.dumps(census))
    if any(r["n_seeds"] != (5 if r["tipo"] == "tipo3" or r.get("variante") else 10) for r in rows):
        raise ValueError("unexpected number of seeds")
    return rows


def seeds_of(row: dict[str, Any]) -> list[int]:
    """Return the seed indices of a request."""
    return list(range(FIRST_SEED, FIRST_SEED + row["n_seeds"]))


def key_of(row: dict[str, Any], k: int) -> str:
    """Return the journal key of re-execution ``k`` of a request."""
    return f"E|{KEY_TAG}|{row['id']}|s{k}"


def body_of(row: dict[str, Any], k: int) -> dict[str, Any]:
    """Return the request body of re-execution ``k`` of a request."""
    return mk.e035_body(row, mk.seed_for(row["id"], k))


def server_for(
    cfg: dict[str, Any], out: Path, label: str, vector: Path | None = None, scale: float = 0.0
) -> mk.Server:
    """Return the server of a pass, with or without the vector."""
    command = mk.server_command(
        Path(cfg["engine"]),
        Path(cfg["weights"]),
        cfg["port"],
        vector,
        scale,
        LAYER if vector is not None else None,
        overrides=cfg.get("server_overrides"),
    )
    return mk.Server(command, out, label, cfg["timeouts"]["server_start"])


def start_checked(cfg: dict[str, Any], server: mk.Server, out: Path) -> dict[str, Any]:
    """Start a server and check its deployment against the expected identities."""
    launch = server.start()
    dep = mk.deployment(server, cfg["expected"])
    mk.keep(out / f"deployment-{server.name}-{server.tag}.json", dep)
    expected = cfg["expected"]
    if not all(dep["checks"].values()) or (
        expected["build_info"] is not None
        and launch["endpoint"]["build_info"] != expected["build_info"]
    ):
        raise SystemExit("deployment differs: " + json.dumps(dep["checks"]))
    return launch


def cmd_residuals(args: argparse.Namespace) -> None:
    """Tokenise every request, read the residuals and keep layer 21."""
    import numpy as np

    cfg = json.loads(args.config.read_text())
    out, work = args.out, args.out / "work"
    if (out / "residuals.json").exists():
        print("residuals already complete")
        return
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {"job": "residuals", "started": mk.now()}
    texts = rows_of(args.moments, args.variants)
    prefix = mk.ANSWER_PREFIX
    servers: list[mk.Server] = []
    mk.install_signal_stop(servers)
    tok_file = work / "tokens.txt"
    if not (out / "tokenization.json").exists():
        mk.write_json(out / "status.json", dict(state, phase="tokenize"))
        plain = server_for(cfg, out, "R-base")
        servers.append(plain)
        start_checked(cfg, plain, out)
        p_tokens = mk.http(
            plain.base,
            "/tokenize",
            {"content": prefix, "add_special": False, "parse_special": False},
        )["tokens"]
        u_tokens = mk.http(
            plain.base,
            "/tokenize",
            {"content": prefix + "unknown", "add_special": False, "parse_special": False},
        )["tokens"]
        if u_tokens[: len(p_tokens)] != p_tokens or len(u_tokens) <= len(p_tokens):
            raise SystemExit("the opening of the answer is not a prefix")
        lines = []
        for row in texts:
            prompt = mk.http(
                plain.base,
                "/apply-template",
                {"messages": row["messages"], "chat_template_kwargs": {"enable_thinking": False}},
            )["prompt"]
            tokens = mk.http(
                plain.base,
                "/tokenize",
                {"content": prompt, "add_special": True, "parse_special": True},
            )["tokens"]
            listed = " ".join(map(str, tokens + p_tokens))
            lines.append(f"{row['id']} {len(tokens) + len(p_tokens)} {listed}\n")
        plain.stop()
        tok_file.write_text("".join(lines))
        (work / "watch.txt").write_text(f"{u_tokens[len(p_tokens)]}\n")
        mk.write_json(
            out / "tokenization.json",
            {
                "prefix_tokens": p_tokens,
                "unknown_token": u_tokens[len(p_tokens)],
                "rows": len(lines),
                "tokens_sha256": mk.file_sha(tok_file),
                "longest": max(int(x.split()[1]) for x in lines),
            },
        )
    tok = json.loads((out / "tokenization.json").read_text())
    if mk.file_sha(tok_file) != tok["tokens_sha256"]:
        raise SystemExit("the token list changed")
    t = cfg["tool"]
    if tok["longest"] > t["ctx"]:
        raise SystemExit("a text is longer than the reader's context")
    acts_prefix = work / "residuals"
    if not Path(str(acts_prefix) + ".f32").exists():
        mk.write_json(out / "status.json", dict(state, phase="compile"))
        tool = mk.compile_reader(
            t["compiler"],
            Path(cfg["reader_source"]),
            Path(cfg["include"]),
            Path(cfg["engine"]),
            t["link"],
            out,
        )
        mk.write_json(out / "reader.json", tool)
        mk.write_json(out / "status.json", dict(state, phase="acts"))
        common_args = [
            "--model",
            cfg["weights"],
            "--ngl",
            str(t["ngl"]),
            "--ctx",
            str(t["ctx"]),
            "--ubatch",
            str(t["ubatch"]),
            "--threads",
            str(t["threads"]),
            "--fa",
            str(t["flash_attn"]),
        ]
        seconds = mk.run_reader(
            Path(tool["binary"]),
            Path(cfg["engine"]),
            [
                "acts",
                *common_args,
                "--tokens",
                str(tok_file),
                "--watch",
                str(work / "watch.txt"),
                "--out",
                str(acts_prefix),
            ],
            out / "reader-acts.log",
            timeout=3000,
        )
        state["acts_seconds"] = round(seconds, 1)
    n_layer, n_embd = cfg["expected"]["n_layer"], cfg["expected"]["n_embd"]
    raw = Path(str(acts_prefix) + ".f32")
    with raw.open("rb") as f:
        header = tuple(int(x) for x in np.frombuffer(f.read(20), dtype="<u4"))
    if header != (mk.ACTS_MAGIC, 1, len(texts), n_layer, n_embd):
        raise SystemExit("the residual file differs from the rows")
    acts = np.fromfile(str(raw), dtype="<f4", offset=20).reshape(len(texts), n_layer, n_embd)
    h = acts[:, LAYER, :].astype(np.float64)
    if not np.isfinite(h).all():
        raise SystemExit("non-finite residuals")
    h.astype("<f4").tofile(str(out / "residui-21.f32"))
    mk.write_json(
        out / "residui-21.json",
        {
            "righe": [x["id"] for x in texts],
            "forma": list(h.shape),
            "dtype": "<f4",
            "sha256": mk.file_sha(out / "residui-21.f32"),
            "strato": LAYER,
        },
    )
    state.update(phase="done", finished=mk.now(), rows=len(texts))
    mk.write_json(out / "residuals.json", state)
    mk.write_json(out / "status.json", state)


def pass_setup(name: str, vector: Path | None) -> dict[str, Any]:
    """Return the setup of a pass.

    Raises:
        ValueError: A pass with the vector and no vector file.
    """
    p = PASSES[name]
    setup = {"pass": name, **p}
    if p["form"] == "cvec":
        if vector is None:
            raise ValueError("pass U8 needs --vector")
        setup.update(
            vector=str(vector), vector_sha256=mk.file_sha(vector), cvec_scale=p["alpha"] * UNIT
        )
    return setup


def cmd_pass(args: argparse.Namespace) -> None:
    """Run one pass, every request with all its seeds, journaled."""
    cfg = json.loads(args.config.read_text())
    name = args.name
    out = args.out / name
    if (out / "pass.json").exists():
        print("pass already complete")
        return
    try:
        setup = pass_setup(name, args.vector)
        rows = rows_of(args.moments, args.variants)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit("preflight failed before the GPU: " + str(error)) from error
    out.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "job": name,
        "setup": setup,
        "started": mk.now(),
        "first_seed": FIRST_SEED,
        "expected_calls": sum(len(seeds_of(r)) for r in rows),
    }
    mk.write_json(out / "status.json", dict(state, phase="preflight"))
    journal = mk.Journal(out / "calls.sqlite")
    servers: list[mk.Server] = []
    mk.install_signal_stop(servers)
    lock, tally = threading.Lock(), {"calls": 0, "http_errors": 0}
    order = sorted({r["context"] for r in rows})
    random.Random(SHUFFLE_SEED).shuffle(order)
    by_context = {c: [r for r in rows if r["context"] == c] for c in order}

    def check(record: dict[str, Any], key: str) -> None:
        with lock:
            tally["calls"] += 1
            tally["http_errors"] += record["status"] != "received"
            systematic = tally["http_errors"] >= 10 and 2 * tally["http_errors"] >= tally["calls"]
        if systematic:
            raise SystemExit("systematic HTTP errors, the last at " + key)

    def work(server: mk.Server) -> int:
        def one_context(context: str) -> int:
            made = 0
            for row in by_context[context]:
                for k in seeds_of(row):
                    key = key_of(row, k)
                    record = mk.call(
                        server.base,
                        journal,
                        key,
                        "E-" + KEY_TAG,
                        body_of(row, k),
                        cfg["timeouts"]["call"],
                    )
                    check(record, key)
                    made += 1
            return made

        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            return sum(pool.map(one_context, order))

    started, restarts = time.monotonic(), 0
    while True:
        if setup["form"] == "cvec":
            server = server_for(cfg, out, "E", Path(setup["vector"]), setup["cvec_scale"])
        else:
            server = server_for(cfg, out, "E")
        servers.append(server)
        start_checked(cfg, server, out)
        if (setup["form"] == "cvec") != ("--control-vector-scaled" in server.command):
            raise SystemExit("server command and pass disagree")
        mk.write_json(out / "status.json", dict(state, phase="calls", restarts=restarts))
        try:
            state["calls_made"] = work(server)
            if not server.alive():
                raise mk.TransportFailureError("server exited at the end of the pass")
            server.stop()
            break
        except mk.TransportFailureError as error:
            dead = not server.alive()
            server.stop()
            if not dead or restarts >= 3:
                raise SystemExit(
                    f"pass stopped: {error}; server dead: {dead}; restarts: {restarts}"
                ) from error
            restarts += 1
            tally.update(calls=0, http_errors=0)
    look: dict[str, dict[str, int]] = {}
    by_id = {r["id"]: r for r in rows}
    for record in journal.rows():
        row = by_id[record["key"].split("|")[2]]
        content, finish = mk.response_text(record)
        score = mk.score_e035(row, content, finish)
        cell = look.setdefault(
            f"{row['tipo']}/{row['arm']}", {"n": 0, "compose": 0, "valid": 0, "unknown": 0}
        )
        for field in ("compose", "valid", "unknown"):
            cell[field] += score[field]
        cell["n"] += 1
    records = journal.rows()
    state.update(
        summary=look,
        journal_calls=len(records),
        seconds=round(time.monotonic() - started, 1),
        server_restarts=restarts,
        http_errors=sum(r["status"] == "http_error" for r in records),
        finished=mk.now(),
    )
    if len(records) != state["expected_calls"] or any(r["status"] == "started" for r in records):
        mk.write_json(out / "status.json", dict(state, phase="incomplete"))
        raise SystemExit("the journal does not hold every call")
    journal.seal()
    state["phase"] = "done"
    mk.write_json(out / "status.json", state)
    mk.write_json(out / "pass.json", state)


def cmd_check(args: argparse.Namespace) -> None:
    """Check the inputs; no server, nothing written."""
    cfg = json.loads(args.config.read_text())
    rows = rows_of(args.moments, args.variants)
    print(
        json.dumps(
            {
                "vector_sha256": mk.file_sha(args.vector) if args.vector else None,
                "rows": len(rows),
                "calls_per_pass": sum(len(seeds_of(r)) for r in rows),
                "passes": sorted(PASSES),
                "weights": cfg["weights"],
            }
        )
    )


def cmd_request(args: argparse.Namespace) -> None:
    """Print the request of one re-execution and the SHA-256 of its bytes."""
    rows = {r["id"]: r for r in rows_of(args.moments, args.variants)}
    row = rows[args.row]
    if args.seed_index not in seeds_of(row):
        raise SystemExit("seed index outside the seeds of the request")
    text = mk.wire(body_of(row, args.seed_index))
    print(json.dumps({"key": key_of(row, args.seed_index), "request_sha256": mk.sha(text)}))
    print(text)


def main() -> None:
    """Parse the command line and run one command."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("residuals", "pass", "check", "request"):
        p = sub.add_parser(name)
        p.add_argument("--moments", type=Path, required=True)
        p.add_argument("--variants", type=Path, required=True)
        if name != "request":
            p.add_argument("--config", type=Path, required=True)
        if name in ("residuals", "pass"):
            p.add_argument("--out", type=Path, required=True)
        if name in ("pass", "check"):
            p.add_argument("--vector", type=Path, default=None)
        if name == "pass":
            p.add_argument("--pass", dest="name", required=True, choices=sorted(PASSES))
        if name == "request":
            p.add_argument("--row", required=True)
            p.add_argument("--seed-index", type=int, required=True)
    args = parser.parse_args()
    commands = {
        "residuals": cmd_residuals,
        "pass": cmd_pass,
        "check": cmd_check,
        "request": cmd_request,
    }
    try:
        commands[args.cmd](args)
    except (ValueError, KeyError, sqlite3.Error) as error:
        raise SystemExit("stopped: " + str(error)) from error


if __name__ == "__main__":
    main()
