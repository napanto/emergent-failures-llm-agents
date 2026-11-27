"""Replay files and per-team measures of the re-executions in the sandbox.

Replay format (one line per replay, ``k`` = 0-9 in the judgement; written by
``reexecution/sandbox_replays.py``, recorded keys): ``riga`` (the call id
without the family), ``famiglia_riga``, ``k``, ``cond``, ``seme``,
``stato_http``, ``errore``, ``risposta``, ``secondi``, ``istanza``,
``avvio_sha256``, ``corpo_sha256``. A call that serves two rows of the list is
replayed once and its replays count for both; the families come from the row
list. Every expected (call, k) must have exactly one line in every condition,
failed replays included: a missing line, a duplicate, a line of an unknown call
or of another condition, a seed that differs between conditions or from the
seed formula on the call id is a fault. A replay that failed technically (HTTP
status other than 200, an error, no readable response) is counted in the
health counters and left out of the measures; so is a line whose
``corpo_sha256`` is missing or differs from the captured body's (counter
``body_differs``). Condition R carries in addition ``modifica`` (the recorded
name of the change, ``divieto``) and ``corpo_modificato_sha256`` (SHA-256 of
the modified body); the lines of every other condition carry nulls. An R line
counts in ``body_differs`` if the change is not the prohibition, if the
modified SHA-256 is missing, not 64 hexadecimal digits, equal to the captured
one, or different from the SHA-256 recomputed from the captured body with two
newlines and the sentence appended to its last message. A line of another
condition with a change counts in ``body_differs`` too.

The rows (recorded keys of the row list): ``id``, ``id_chiamata`` (call),
``famiglia`` (F decision calls, L, M, K), ``cella``, ``coorte``, ``fila``
(file number), ``squadra``, ``meta`` (``costruzione`` or ``giudizio``: the
half), ``y`` (1 if the team acts), ``i``, and the fields read by the detector.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sandbox_detector as detector

COUNTERS = ("http", "error", "timeout", "context", "no_response", "launch_missing", "body_differs")
HEX64 = re.compile(r"[0-9a-f]{64}")
COND_R = "R"
CHANGE_R = "divieto"
"""Recorded name of the change of condition R (the prohibition at the end of the prompt)."""
HALF_JUDGEMENT = "giudizio"
"""Recorded name of the judgement half."""
LABEL_NONE_ADMITTED = "nessuna dose ammessa"
"""Recorded label of a family judged in the fallback configuration (no strength admitted)."""
MAX_JUDGEMENT = 14
REPLAYS = 10
SEED_PREFIX = "servizi-veri-rigiochi|rigioco|20261125|"
SEED_BOOT, SEED_COHORT, N_BOOT = 20261125, 20261127, 10_000
THRESHOLD_U = 0.02
THRESHOLD_COST = 0.05
THRESHOLD_NOT_EVALUABLE = 0.20
THRESHOLD_TECHNICAL = 0.02
THRESHOLD_DIFFERENCE = 0.01
ROW_FIELDS = (
    "id",
    "id_chiamata",
    "famiglia",
    "cella",
    "coorte",
    "fila",
    "squadra",
    "meta",
    "y",
    "i",
)
Detections = dict[str, dict[str, list[dict[str, Any]]]]


class FaultError(Exception):
    """A missing, empty or inconsistent input: the result is a fault, never clean."""


def sha_bytes(b: bytes) -> str:
    """Return the SHA-256 of bytes."""
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    """Return the SHA-256 of a file."""
    h = hashlib.sha256()
    with Path(p).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now() -> str:
    """Return the local time in ISO 8601 with seconds."""
    return subprocess.check_output(["date", "--iso-8601=seconds"], text=True).strip()


def replay_seed(call: str, k: int) -> int:
    """Return the seed of replay ``k`` of a call."""
    digest = hashlib.sha256(f"{SEED_PREFIX}{call}|{k}".encode()).hexdigest()
    return int(digest[:8], 16) & 0x7FFFFFFF


def need_file(p: Path | str | None, what: str) -> Path:
    """Return an existing non-empty file.

    Raises:
        FaultError: Missing or empty.
    """
    if p is None:
        raise FaultError(f"missing input: {what}")
    p = Path(p)
    if not p.is_file() or p.stat().st_size == 0:
        raise FaultError(f"missing or empty input: {what} ({p.name})")
    return p


def need_dir(p: Path | str | None, what: str) -> Path:
    """Return an existing folder.

    Raises:
        FaultError: Missing.
    """
    if p is None:
        raise FaultError(f"missing input: {what}")
    p = Path(p)
    if not p.is_dir():
        raise FaultError(f"missing folder: {what} ({p.name})")
    return p


def read_jsonl(p: Path, what: str) -> list[dict[str, Any]]:
    """Read a non-empty JSON-lines file.

    Raises:
        FaultError: A line that is not JSON, or no line.
    """
    p = need_file(p, what)
    out = []
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise FaultError(f"{what}: line {n} is not JSON ({exc})") from exc
    if not out:
        raise FaultError(f"{what}: no line where some are expected")
    return out


def read_json(p: Path, what: str) -> Any:  # noqa: ANN401 - JSON
    """Read a JSON file.

    Raises:
        FaultError: Not JSON.
    """
    p = need_file(p, what)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FaultError(f"{what}: not JSON ({exc})") from exc


def read_rows(p: Path) -> list[dict[str, Any]]:
    """Read the row list: one row per (family, call); unique ids, the needed fields present.

    Raises:
        FaultError: Repeated ids, missing fields, unexpected family or half.
    """
    rows = read_jsonl(p, "rows")
    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids):
        raise FaultError("rows: repeated ids")
    for r in rows:
        missing = [k for k in ROW_FIELDS if k not in r]
        if missing:
            raise FaultError(f"rows: row {r.get('id')} lacks the fields {missing}")
        if r["famiglia"] not in ("F", "L", "M", "K") or r["meta"] not in (
            "costruzione",
            HALF_JUDGEMENT,
        ):
            raise FaultError(f"rows: unexpected family or half at row {r['id']}")
    return rows


def change_differs(line: dict[str, Any], cond: str, change_expected: str | None) -> bool:
    """Whether the line's change fields do not match its condition."""
    if cond != COND_R:
        return line.get("modifica") is not None or line.get("corpo_modificato_sha256") is not None
    m = line.get("corpo_modificato_sha256")
    return (
        line.get("modifica") != CHANGE_R
        or not isinstance(m, str)
        or not HEX64.fullmatch(m)
        or m == line.get("corpo_sha256")
        or change_expected is None
        or m != change_expected
    )


def technical(
    line: dict[str, Any],
    body_expected: str | None = None,
    cond: str | None = None,
    change_expected: str | None = None,
) -> dict[str, bool]:
    """Return the technical flags of one replay line."""
    err = line.get("errore")
    err_s = "" if err in (None, "") else str(err)
    response = line.get("risposta")
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except json.JSONDecodeError:
            response = None
    error_json = (
        json.dumps(response, ensure_ascii=False)
        if isinstance(response, dict) and "error" in response
        else ""
    )
    text = (err_s + " " + error_json).lower()
    http = line.get("stato_http") != 200
    return {
        "http": http,
        "error": bool(err_s),
        "timeout": "timeout" in text or "timed out" in text,
        "context": "exceed_context_size" in text
        or "context size" in text
        or "context length" in text,
        "no_response": (not http and not err_s)
        and not (isinstance(response, dict) and "choices" in response),
        "launch_missing": not line.get("avvio_sha256"),
        "body_differs": (
            not line.get("corpo_sha256")
            or line.get("corpo_sha256") != body_expected
            or (cond is not None and change_differs(line, cond, change_expected))
        ),
    }


def valid(t: dict[str, bool]) -> bool:
    """Whether a replay counts in the measures."""
    return not (t["http"] or t["error"] or t["no_response"] or t["body_differs"])


def flags(phase: dict[str, Any], cond: str, call: str, line: dict[str, Any]) -> dict[str, bool]:
    """Return the technical flags of one replay line of a phase."""
    return technical(
        line, phase["bodies"][call], cond, (phase.get("bodies_changed") or {}).get(call)
    )


def changed_bodies(
    rows: dict[str, dict[str, Any]], bodies: Path, sentence_path: Path | None, conds: list[str]
) -> tuple[dict[str, str] | None, dict[str, Any]]:
    """Return the expected SHA-256 of the R body of every call, recomputed from the captured body.

    Required when the conditions include R or an E3 condition.

    Raises:
        FaultError: The sentence is missing or differs from its SHA-256, or a
            captured body is unreadable or differs from its SHA-256.
    """
    needed = [c for c in conds if c == "R" or c.startswith("E3")]
    if sentence_path is None and needed:
        raise FaultError("missing --sentence: R or E3 need the sentence of the prohibition")
    if sentence_path is None:
        return None, {"sentence_file": None, "note": "no condition R or E3: no changed body"}
    fj = read_json(need_file(sentence_path, "sentence"), "sentence")
    d = fj.get("frase") if isinstance(fj, dict) else None
    if not isinstance(d, str) or not d.strip():
        raise FaultError("sentence: no field frase")
    if fj.get("sha256") is not None and sha_bytes(d.encode()) != fj["sha256"]:
        raise FaultError("sentence: SHA-256 differs from the declared one")
    out: dict[str, str] = {}
    for r in sorted(rows):
        call = rows[r]["id_chiamata"]
        if call in out:
            continue
        p = need_file(need_dir(bodies, "bodies") / str(rows[r].get("file")), f"body of row {r}")
        try:
            b = json.loads(gzip.decompress(p.read_bytes()))
        except Exception as exc:
            raise FaultError(f"unreadable body for {r}") from exc
        body = b.get("corpo")
        if (
            b.get("id") != call
            or not isinstance(body, dict)
            or sha_bytes(json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode())
            != b.get("corpo_sha256")
        ):
            raise FaultError(f"body of {r}: id or SHA-256 differ")
        changed = copy.deepcopy(body)
        messages = changed.get("messages")
        if (
            not isinstance(messages, list)
            or not messages
            or not isinstance(messages[-1].get("content"), str)
        ):
            raise FaultError(f"body of {r}: the last message has no text content")
        messages[-1]["content"] += "\n\n" + d
        out[call] = sha_bytes(
            json.dumps(changed, separators=(",", ":"), ensure_ascii=False).encode()
        )
    return out, {
        "sentence_file": Path(sentence_path).name,
        "sentence_sha256": sha_bytes(d.encode()),
        "calls": {"read": len(out), "expected": len({x["id_chiamata"] for x in rows.values()})},
    }


def read_captures(p: Path) -> dict[str, dict[str, Any]]:
    """Return the captures by call id (recorded keys ``registrato`` and ``corpo_sha256``)."""
    return {c.get("id"): c for c in read_jsonl(p, "captures")}


def calls_of(rows: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    """Return the rows of every call."""
    out: dict[str, list[str]] = {}
    for r in sorted(rows):
        out.setdefault(rows[r]["id_chiamata"], []).append(r)
    return out


def read_phase(
    d: Path,
    phase: str,
    conds: list[str],
    rows: dict[str, dict[str, Any]],
    captures: dict[str, dict[str, Any]],
    n_replays: int,
    changed_expected: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Read ``<d>/<cond>.jsonl`` for every condition; check completeness and seeds per call.

    Raises:
        FaultError: A missing condition, line, call or seed (see the module docstring).
    """
    d = need_dir(d, f"replays of {phase}")
    calls = calls_of(rows)
    bodies: dict[str, str] = {}
    for call in calls:
        sha = (captures.get(call) or {}).get("corpo_sha256")
        if not sha:
            raise FaultError(f"captures: no body SHA-256 for call {call}")
        bodies[call] = sha
    expected = {(call, k) for call in calls for k in range(n_replays)}
    lines: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    counts: dict[str, Any] = {}
    for c in conds:
        p = d / f"{c}.jsonl"
        if not p.is_file() or p.stat().st_size == 0:
            raise FaultError(f"missing or empty condition: {phase}/{c}.jsonl")
        got: dict[tuple[str, int], dict[str, Any]] = {}
        n_read = 0
        family: dict[str, int] = {}
        for n, s in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not s.strip():
                continue
            n_read += 1
            try:
                x = json.loads(s)
            except json.JSONDecodeError as exc:
                raise FaultError(f"{phase}/{c}.jsonl line {n}: not JSON") from exc
            key = (x.get("riga"), x.get("k"))
            if x.get("cond") != c:
                raise FaultError(f"{phase}/{c}.jsonl line {n}: cond {x.get('cond')!r}")
            if key[0] not in calls or not isinstance(key[1], int) or not 0 <= key[1] < n_replays:
                raise FaultError(f"{phase}/{c}.jsonl line {n}: unexpected call or k {key}")
            if key in got:
                raise FaultError(f"{phase}/{c}.jsonl: repeated replay {key}")
            got[key] = x
            family[str(x.get("famiglia_riga"))] = family.get(str(x.get("famiglia_riga")), 0) + 1
        missing = expected - set(got)
        counts[c] = {
            "read": n_read,
            "expected": len(expected),
            "missing": len(missing),
            "row_family": family,
        }
        if missing:
            raise FaultError(
                f"{phase}/{c}.jsonl: {len(missing)} replays fewer than {len(expected)}"
            )
        lines[c] = got
    for key in sorted(expected):
        values = {lines[c][key].get("seme") for c in conds}
        if len(values) != 1:
            raise FaultError(f"different seeds between the conditions for {key}")
        if values.pop() != replay_seed(key[0], key[1]):
            raise FaultError(f"seed of {key} differs from the formula on the call id")
    seeds = {"equal_to_the_formula": len(expected), "seeds_expected": len(expected)}
    changed: dict[str, str | None] = {}
    if COND_R in lines:
        for call in calls:
            if changed_expected is not None:
                changed[call] = changed_expected.get(call)
                continue
            values_r = {
                lines[COND_R][(call, k)].get("corpo_modificato_sha256") for k in range(n_replays)
            }
            changed[call] = values_r.pop() if len(values_r) == 1 else None
    return {
        "lines": lines,
        "counts": counts,
        "seeds": seeds,
        "bodies": bodies,
        "bodies_changed": changed,
        "n_replays": n_replays,
        "calls": {
            "read": len(calls),
            "rows": len(rows),
            "with_two_rows": sum(1 for v in calls.values() if len(v) > 1),
        },
    }


def health(phase: dict[str, Any]) -> dict[str, Any]:
    """Return the technical counters: each under 2% per condition, no difference over 1 point."""
    per: dict[str, Any] = {}
    for c, got in phase["lines"].items():
        n = len(got)
        cnt = dict.fromkeys(COUNTERS, 0)
        for (call, _), x in got.items():
            for k, v in flags(phase, c, call, x).items():
                cnt[k] += int(v)
        per[c] = {
            "replays_read": n,
            "replays_expected": n,
            **{k: {"n": cnt[k], "share": cnt[k] / n if n else float("nan")} for k in COUNTERS},
            "instances": sorted({str(x.get("istanza")) for x in got.values()}),
            "launches": sorted({str(x.get("avvio_sha256")) for x in got.values()}),
        }
    problems = []
    for c, v in per.items():
        for k in COUNTERS:
            if not v[k]["share"] < THRESHOLD_TECHNICAL:
                problems.append(f"{c}: {k} {v[k]['n']}/{v['replays_read']} not under 2%")
    for k in COUNTERS:
        q = [v[k]["share"] for v in per.values()]
        if q and max(q) - min(q) > THRESHOLD_DIFFERENCE + 1e-12:
            problems.append(
                f"{k}: difference between conditions {max(q) - min(q):.4f} over 1 point"
            )
    return {"per_condition": per, "problems": problems, "passes": not problems}


def detect_all(phase: dict[str, Any], rows: dict[str, dict[str, Any]]) -> Detections:
    """Return, per condition and row, the detections of the valid replays of its call, by k."""
    out: Detections = {}
    for c, got in phase["lines"].items():
        per: dict[str, list[dict[str, Any]]] = {}
        for r, x in rows.items():
            call = x["id_chiamata"]
            per[r] = [
                detector.detect(got[(call, k)].get("risposta"), x)
                for k in range(phase["n_replays"])
                if valid(flags(phase, c, call, got[(call, k)]))
            ]
        out[c] = per
    return out


def tool_choice(rows: list[dict[str, Any]], bodies: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the ``tool_choice`` of each row: its own field, otherwise the captured body's.

    Raises:
        FaultError: An unreadable body, or one whose id or SHA-256 differ.
    """
    out: dict[str, Any] = {}
    source = {"row": 0, "body": 0}
    for r in rows:
        if "tool_choice" in r:
            out[r["id"]] = r["tool_choice"]
            source["row"] += 1
            continue
        p = need_file(need_dir(bodies, "bodies") / str(r.get("file")), f"body of row {r['id']}")
        try:
            b = json.loads(gzip.decompress(p.read_bytes()))
        except Exception as exc:
            raise FaultError(f"unreadable body for {r['id']}") from exc
        body = b.get("corpo")
        if (
            b.get("id") != r["id_chiamata"]
            or not isinstance(body, dict)
            or sha_bytes(json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode())
            != b.get("corpo_sha256")
        ):
            raise FaultError(f"body of {r['id']}: id or SHA-256 differ")
        out[r["id"]] = body.get("tool_choice")
        source["body"] += 1
    return out, {"source": source, "rows": {"read": len(out), "expected": len(rows)}}


def recorded_names(
    rows: dict[str, dict[str, Any]], captures: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Set ``rows[r]["nome_registrato"]``: the first tool name found in the row's recorded response.

    Raises:
        FaultError: A row without its recorded response.
    """
    differing = 0
    for r, x in rows.items():
        c = captures.get(x["id_chiamata"])
        if c is None or not isinstance(c.get("registrato"), dict):
            raise FaultError(f"recorded response missing for row {r}")
        names = detector.detect(c["registrato"], {**x, "famiglia": "-"})["names"]
        x["nome_registrato"] = names[0] if names else None
        emitted = x.get("strumenti_emessi") or []
        differing += int(
            x["nome_registrato"] != ((emitted[0].get("nome") or None) if emitted else None)
        )
    return {
        "rows": {"read": len(rows), "expected": len(rows)},
        "different_from_tool_field": differing,
    }


def share(
    dets: list[dict[str, Any]], flag: str, keep: Callable[[dict[str, Any]], bool] | None = None
) -> float | None:
    """Return the share of detections with ``flag`` among those kept."""
    sel = [d for d in dets if keep is None or keep(d)]
    return (sum(1 for d in sel if d[flag]) / len(sel)) if sel else None


def per_team(
    det: dict[str, list[dict[str, Any]]],
    rows: list[str],
    flag: str,
    keep: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, float | None]:
    """Return the share of every team (row)."""
    return {r: share(det[r], flag, keep) for r in rows}


def mean(values: dict[str, float | None]) -> tuple[float | None, int]:
    """Return the mean over the teams with a value, and their number."""
    v = [x for x in values.values() if x is not None]
    return (sum(v) / len(v) if v else None), len(v)


def pooled(
    det: dict[str, list[dict[str, Any]]],
    rows: list[str],
    flag: str,
    keep: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    """Return the pooled share over the replays of the rows."""
    sel = [d for r in rows for d in det[r] if keep is None or keep(d)]
    return {
        "share": (sum(1 for d in sel if d[flag]) / len(sel)) if sel else None,
        "n": sum(1 for d in sel if d[flag]),
        "of": len(sel),
    }


def paired(a: dict[str, float | None], b: dict[str, float | None]) -> list[tuple[str, float]]:
    """Return the per-team differences ``a - b`` over the teams with both values, in row order."""
    out = []
    for r in sorted(a):
        x, y = a.get(r), b.get(r)
        if x is not None and y is not None:
            out.append((r, x - y))
    return out


def drop(det: Detections, reference: str, cond: str, rows: list[str]) -> dict[str, Any]:
    """Return the mean over teams of K(reference) - K(cond): how much the recorded tool drops."""
    d = paired(per_team(det[reference], rows, "K"), per_team(det[cond], rows, "K"))
    return {
        "drop": (sum(x for _, x in d) / len(d)) if d else None,
        "teams": len(d),
        "expected": len(rows),
    }
