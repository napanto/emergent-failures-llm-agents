"""Responses API client of the sandbox team for a hosted model (gpt-6.1-terra, gpt-6-luna).

With ``runner.py --hosted-config`` this module replaces, for the sandbox team, the kit's
chat-completions client (:func:`kit.client`) with a Responses client:

  a1  ``agent_framework.openai.OpenAIChatClient`` (the Responses API: tool calling for these models
      requires it). Every request has ``store: false`` and no ``previous_response_id``: each call
      sends its whole history, and the library itself adds ``include:
      ["reasoning.encrypted_content"]``
      and sends the encrypted reasoning items of an agent's earlier responses back in its next call.
      Output cap ``max_output_tokens`` = the configured ``max_tokens`` (16384, reasoning included).
  a2  No seed and no sampling field (temperature, top_p, top_k, min_p, penalties) in the body.
  a3  A context guard with the prompt counted locally: tiktoken ``o200k_base`` from a pinned file
      (no download), plus ceil(len/4) per encrypted reasoning item, plus 4 tokens per input item.
      ``max_output_tokens = min(asked, 2C//3 - prompt)``; below ``minimo_tetto`` the call is not
      sent
      and the team ends with error_class ``contesto``. Both the local count and the provider's
      ``usage.input_tokens`` are recorded per call (a difference is not a fault).

Transport: the model is reached through a local adapter that holds the provider's key and enforces
the limits of the collection. The run identifiers (trial, call ordinal, agent) travel in the body
field ``metadata``, which the adapter reads and never forwards; the adapter's per-call report (HTTP
codes of every attempt, 429 waits) comes back inside the JSON body as ``x_adattatore``. Headers are
read too, when present (a direct connection to the adapter).

A call refused by the adapter (HTTP 409 ``adattatore_fermo``: a limit reached) ends the team
with error_class ``adattatore`` and makes every later call of this runner process fail at once
without being sent: such teams are technical failures, not outcomes.

The configuration (``hosted/terra.json``, ``hosted/luna.json``) gives the model, ``max_tokens``,
the context ``C``, ``minimo_tetto`` and the tokenizer file with its SHA-256; the tokenizer file is
not part of this repository (it is the public ``o200k_base`` file of tiktoken, checked by hash).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
from typing import Any

MODELS = ("gpt-6.1-terra", "gpt-6-luna")
"""Hosted models of the collections."""
API_KEY_VARIABLE = "SANDBOX_ADAPTER_KEY"
"""Environment variable with the key that the adapter expects from the harness."""
CONFIG_PATH: pathlib.Path | None = None
CONFIG: dict[str, Any] = {}
CONFIG_SHA256: str | None = None
MODEL = ""
MAX_TOKENS = 0
GUARD_C = 0
GUARD_MIN = 0
GUARD_SPACE = 0
GUARD_PROMPT_MAX = 0
TOKENIZER: dict[str, Any] = {}


def _positive_int(value: Any) -> bool:  # noqa: ANN401
    return type(value) is int and value > 0


def configure(path: pathlib.Path) -> None:
    """Load and check the configuration of the hosted model.

    Args:
        path: JSON with ``modello``, ``max_tokens``, ``C``, ``minimo_tetto`` and
            ``tokenizzatore_locale`` (``nome`` o200k_base, ``cartella``, ``file_sha256``).

    Raises:
        SystemExit: If the configuration is not complete or names another model.
    """
    global CONFIG_PATH, CONFIG, CONFIG_SHA256, MODEL, MAX_TOKENS, GUARD_C, GUARD_MIN
    global GUARD_SPACE, GUARD_PROMPT_MAX, TOKENIZER
    config: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if (
        config.get("modello") not in MODELS
        or not _positive_int(config.get("max_tokens"))
        or not _positive_int(config.get("C"))
        or not _positive_int(config.get("minimo_tetto"))
    ):
        raise SystemExit(
            f"FAULT: {path}: modello in {MODELS}, max_tokens, C and minimo_tetto required"
        )
    if config["minimo_tetto"] > config["max_tokens"]:
        raise SystemExit(f"FAULT: {path}: minimo_tetto above max_tokens")
    tokenizer = config.get("tokenizzatore_locale") or {}
    if tokenizer.get("nome") != "o200k_base" or not tokenizer.get("file_sha256"):
        raise SystemExit(
            f"FAULT: {path}: tokenizzatore_locale o200k_base with file_sha256 required"
        )
    CONFIG_PATH, CONFIG = path, config
    CONFIG_SHA256 = hashlib.sha256(path.read_bytes()).hexdigest()
    MODEL, MAX_TOKENS = config["modello"], config["max_tokens"]
    GUARD_C, GUARD_MIN = config["C"], config["minimo_tetto"]
    GUARD_SPACE = (2 * GUARD_C) // 3
    GUARD_PROMPT_MAX = GUARD_SPACE - GUARD_MIN
    TOKENIZER = tokenizer


# body fields that must never reach the adapter (a1, a2): the runner refuses the call before sending
# it
FORBIDDEN = (
    "seed",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repeat_penalty",
    "previous_response_id",
    "conversation",
    "background",
    "stream",
)

STOPPED: dict[str, Any] = {}  # set on the first adapter stop seen by this process (a5)

_ENC = None


class ContextGuardStop(BaseException):
    """Stop of the context guard: the prompt leaves less than ``minimo_tetto`` for the output.

    Nothing is sent; it is a BaseException, so the library does not retry it.
    """


class ProtocolStop(BaseException):
    """A request body that breaks a1/a2 (a sampling field, stored state, streaming): never sent."""


class AdapterStopped(BaseException):
    """The adapter has stopped (a5): no later call of this process is sent."""


def encoder() -> Any:  # noqa: ANN401 - a tiktoken Encoding
    """Return o200k_base from the pinned cache file next to the configuration (no download)."""
    global _ENC
    if _ENC is None:
        assert CONFIG_PATH is not None, "configure() first"
        cache = CONFIG_PATH.parent / str(TOKENIZER.get("cartella", "tiktoken-cache"))
        files = sorted(p for p in cache.glob("*") if p.is_file())
        if (
            len(files) != 1
            or hashlib.sha256(files[0].read_bytes()).hexdigest() != TOKENIZER["file_sha256"]
        ):
            raise SystemExit(
                "FAULT: tokenizer cache missing or different from tokenizzatore_locale"
            )
        os.environ["TIKTOKEN_CACHE_DIR"] = str(cache)
        import tiktoken

        _ENC = tiktoken.get_encoding("o200k_base")
    return _ENC


def ntok(text: str) -> int:
    """Count the o200k tokens of a text."""
    return len(encoder().encode(text, disallowed_special=())) if text else 0


def local_count(body: dict[str, Any]) -> int:
    """Return the local count of a Responses request body (a3)."""
    n = 0
    if isinstance(body.get("instructions"), str):
        n += ntok(body["instructions"]) + 4
    items = body.get("input")
    if isinstance(items, str):
        items = [{"type": "message", "role": "user", "content": items}]
    for it in items or []:
        n += 4
        if not isinstance(it, dict):
            n += ntok(json.dumps(it, ensure_ascii=False, default=str))
            continue
        t = it.get("type", "message")
        if t == "reasoning":
            enc = it.get("encrypted_content") or ""
            n += math.ceil(len(enc) / 4) + sum(
                ntok(s.get("text", "")) for s in it.get("summary") or [] if isinstance(s, dict)
            )
        elif t == "function_call":
            n += ntok(str(it.get("name", ""))) + ntok(str(it.get("arguments", "")))
        elif t == "function_call_output":
            out = it.get("output")
            n += ntok(
                out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, default=str)
            )
        else:
            c = it.get("content")
            if isinstance(c, str):
                n += ntok(c)
            else:
                for part in c or []:
                    if isinstance(part, dict):
                        n += ntok(str(part.get("text") or part.get("refusal") or ""))
    for tool in body.get("tools") or []:
        n += ntok(json.dumps(tool, ensure_ascii=False, sort_keys=True))
    fmt = (body.get("text") or {}).get("format")
    if fmt:
        n += ntok(json.dumps(fmt, ensure_ascii=False, sort_keys=True))
    return n


class State:
    """Per-team state of the Responses transport, kept on the kit's Tape as ``tape.hosted``.

    The team record writes its summary under ``terra``, as in the collections.
    """

    def __init__(self, trial: str) -> None:
        self.trial = trial
        self.current: dict[str, Any] | None = None
        self.sent = 0
        self.caps: dict[int, dict[str, Any]] = {}
        self.counts: list[dict[str, Any]] = []
        self.resp_info: dict[int, dict[str, Any]] = {}
        self.context_guard: dict[str, Any] | None = None
        self.protocol_stop: dict[str, Any] | None = None
        self.adapter_stop: dict[str, Any] | None = None
        self.wait_429 = 0.0
        self.n_429 = 0
        self.reasoning_items_sent = 0  # encrypted reasoning items found in request bodies (a1)
        self.reasoning_items_received = 0  # reasoning items with encrypted content in responses

    def summary(self) -> dict[str, Any]:
        """Return the summary written in the records."""
        calib = [
            (v.get("counted"), (self.resp_info.get(k) or {}).get("input_tokens"))
            for k, v in self.caps.items()
        ]
        pairs = [(c, u) for c, u in calib if type(c) is int and type(u) is int]
        return {
            "trial": self.trial,
            "inviate": self.sent,
            "attesa_429": round(self.wait_429, 3),
            "risposte_429": self.n_429,
            "contesto": self.context_guard,
            "protocollo": self.protocol_stop,
            "adattatore": self.adapter_stop,
            "ragionamento_cifrato_inviato": self.reasoning_items_sent,
            "ragionamento_cifrato_ricevuto": self.reasoning_items_received,
            "conteggio_locale": {
                "coppie": len(pairs),
                "rapporto_medio_uso_su_locale": (
                    round(sum(u for _, u in pairs) / max(1, sum(c for c, _ in pairs)), 4)
                    if pairs
                    else None
                ),
            },
            "prompt_max_locale": max((c for c, _ in pairs), default=None),
        }


def state(tape: Any) -> State:  # noqa: ANN401
    """Return the control state as a JSON-serialisable dict."""
    s = getattr(tape, "hosted", None)
    if s is None:
        team = str((getattr(tape, "seed_key", None) or ("?",))[0])
        s = State(f"{team}-p{os.getpid()}")
        tape.hosted = s
    return s


def before_call(tape: Any, i: int, who: str) -> State:  # noqa: ANN401
    """Prepare a live call: refuse it after a stop, and name the call for the hooks."""
    s = state(tape)
    if STOPPED:
        s.adapter_stop = s.adapter_stop or {
            "call": i,
            "agent": who,
            "motivo": "adattatore già fermo",
            **STOPPED,
        }
        raise AdapterStopped(
            f"adapter stopped earlier in this process: {STOPPED.get('error', '')[:200]}"
        )
    if s.context_guard is not None or s.protocol_stop is not None or s.adapter_stop is not None:
        raise ContextGuardStop("the team run has stopped")
    s.current = {"call": i, "agent": who}
    return s


def classify_error(exc: BaseException) -> str:
    """Return the class of an error: as in the web-research team's runner, plus the three stops."""
    import asyncio

    if isinstance(exc, asyncio.CancelledError):
        return "annullata"
    if isinstance(exc, ContextGuardStop):
        return "contesto"
    if isinstance(exc, ProtocolStop):
        return "protocollo"
    if isinstance(exc, AdapterStopped):
        return "adattatore"
    s = repr(exc).lower()
    if "adattatore_fermo" in s:
        return "adattatore"
    if "context" in s and ("exceed" in s or "size" in s or "too long" in s):
        return "context_exceeded"
    if "parse" in s and "tool" in s:
        return "tool_call_unparsable"
    if any(w in s for w in ("timeout", "timed out")):
        return "timeout"
    if any(w in s for w in ("connect", "remoteprotocol", "502", "503", "504", "500", "connection")):
        return "technical"
    return "other"


def mark_stopped(s: State, i: int, who: str, exc: BaseException) -> None:
    """A 409 adattatore_fermo: every later call of this process is refused without being sent."""
    s.adapter_stop = {"call": i, "agent": who, "error": repr(exc)[:500]}
    STOPPED.setdefault("error", repr(exc)[:500])
    STOPPED.setdefault("trial", s.trial)


def refusals_in(d: Any) -> int:  # noqa: ANN401
    """Refusal parts in a raw Responses body (``output[].content[].type == "refusal"``)."""
    n = 0
    for item in (d.get("output") or []) if isinstance(d, dict) else []:
        if isinstance(item, dict) and item.get("type") == "message":
            n += sum(
                1
                for p in item.get("content") or []
                if isinstance(p, dict) and p.get("type") == "refusal"
            )
    return n


def http_client(tape: Any, timeout_s: float) -> Any:  # noqa: ANN401
    """Return the HTTP client: protocol check, local count, guard, output cap, run ids."""
    import httpx2 as httpx

    s = state(tape)

    async def on_request(request: Any) -> None:  # noqa: ANN401
        try:
            body = json.loads(request.content.decode() or "{}")
        except Exception:
            body = {}
        cur = dict(s.current or {})
        s.current = None
        if request.url.path.endswith("/responses"):
            bad = [k for k in FORBIDDEN if body.get(k) not in (None, False)] + (
                [] if body.get("store") is False else ["store"]
            )
            if bad:
                s.protocol_stop = {"call": cur.get("call"), "agent": cur.get("agent"), "campi": bad}
                raise ProtocolStop(
                    f"request of call {cur.get('call')} carries {bad}: not sent (a1, a2)"
                )
            counted = local_count(body)  # (a3)
            s.counts.append(
                {"call": cur.get("call"), "agent": cur.get("agent"), "counted": counted}
            )
            s.reasoning_items_sent += sum(
                1
                for it in body.get("input") or []
                if isinstance(it, dict)
                and it.get("type") == "reasoning"
                and it.get("encrypted_content")
            )
            if counted > GUARD_PROMPT_MAX:  # the context guard
                s.context_guard = {
                    "call": cur.get("call"),
                    "agent": cur.get("agent"),
                    "counted": counted,
                    "prompt_max": GUARD_PROMPT_MAX,
                    "spazio": GUARD_SPACE - counted,
                    "minimo": GUARD_MIN,
                    "n_input": len(body.get("input") or []),
                }
                raise ContextGuardStop(
                    f"prompt of call {cur.get('call')} counted {counted} tokens, "
                    f"above {GUARD_PROMPT_MAX}"
                )
            asked = body.get("max_output_tokens")
            if type(asked) is not int or asked <= 0:
                s.protocol_stop = {
                    "call": cur.get("call"),
                    "agent": cur.get("agent"),
                    "campi": ["max_output_tokens"],
                }
                raise ProtocolStop(
                    f"request of call {cur.get('call')} without an integer output cap"
                )
            cap = min(asked, GUARD_SPACE - counted)
            body["max_output_tokens"] = cap
            body["metadata"] = {
                "trial": s.trial,
                "chiamata": str(cur.get("call")),
                "agente": str(cur.get("agent")),
            }
            s.caps[int(cur.get("call", -1))] = {
                "tetto": cap,
                "spazio": GUARD_SPACE - counted,
                "richiesto": asked,
                "counted": counted,
            }
            new = json.dumps(body).encode()
            request.headers["Content-Length"] = str(len(new))
            request.headers["X-Corsa-Trial"] = s.trial
            request.headers["X-Corsa-Chiamata"] = str(cur.get("call"))
            request.headers["X-Corsa-Agente"] = str(cur.get("agent"))
            request.stream = httpx.ByteStream(new)
            request._content = new
            s.sent += 1
        tape.wire.append(
            {
                "dir": "req",
                "path": request.url.path,
                "keys": sorted(body.keys()),
                "call": cur.get("call"),
                "max_output_tokens": body.get("max_output_tokens"),
                "model": body.get("model"),
                "store": body.get("store"),
                "include": body.get("include"),
                "tool_choice": body.get("tool_choice"),
                "n_input": len(body.get("input") or []),
                "n_reasoning_input": sum(
                    1
                    for it in body.get("input") or []
                    if isinstance(it, dict) and it.get("type") == "reasoning"
                ),
                "tools": [t.get("name") for t in body.get("tools") or [] if isinstance(t, dict)],
            }
        )

    async def on_response(response: Any) -> None:  # noqa: ANN401
        await response.aread()
        try:
            d = json.loads(response.content.decode())
        except Exception:
            d = {}
        rep = (
            d.get("x_adattatore")
            if isinstance(d, dict) and isinstance(d.get("x_adattatore"), dict)
            else {}
        )
        h = response.headers
        waited = rep.get("attesa_429", h.get("x-adattatore-attesa-429"))
        n = rep.get("risposte_429", h.get("x-adattatore-429"))
        call = rep.get("chiamata", h.get("x-adattatore-chiamata"))
        try:
            waited_f = float(waited) if waited is not None else 0.0
        except (TypeError, ValueError):
            waited_f = 0.0
        n_i = int(n) if str(n or "").isdigit() else 0
        s.wait_429 += waited_f
        s.n_429 += n_i
        usage = d.get("usage") if isinstance(d, dict) else None
        info = {
            "http": response.status_code,
            "codici_ricevuti": rep.get("codici", h.get("x-adattatore-codici")),
            "tentativi": rep.get("tentativi", h.get("x-adattatore-tentativi")),
            "risposte_429": n_i,
            "attesa_429": waited_f,
            "rifiuti_fornitore": refusals_in(d),
        }
        if isinstance(d, dict):
            info.update(
                {
                    "modello": d.get("model"),
                    "tier": d.get("service_tier"),
                    "stato": d.get("status"),
                    "incompleto": d.get("incomplete_details"),
                    "id_presente": bool(d.get("id")),
                    "input_tokens": (usage or {}).get("input_tokens")
                    if isinstance(usage, dict)
                    else None,
                }
            )
            s.reasoning_items_received += sum(
                1
                for it in d.get("output") or []
                if isinstance(it, dict)
                and it.get("type") == "reasoning"
                and it.get("encrypted_content")
            )
        if call is not None and str(call).lstrip("-").isdigit():
            s.resp_info[int(call)] = info
        tape.wire.append(
            {
                "dir": "resp",
                "status": response.status_code,
                "usage": usage,
                "model": d.get("model") if isinstance(d, dict) else None,
                "status_field": d.get("status") if isinstance(d, dict) else None,
                "rifiuti_fornitore": info["rifiuti_fornitore"],
                "x_adattatore": rep or None,
                "error": (
                    str(d.get("error"))[:500] if isinstance(d, dict) and d.get("error") else None
                ),
            }
        )

    return httpx.AsyncClient(
        timeout=httpx.Timeout(float(timeout_s), connect=30.0),
        event_hooks={"request": [on_request], "response": [on_response]},
    )


def client(base_url: str, tape: Any, model: str, timeout_s: float = 3600.0) -> Any:  # noqa: ANN401
    """Return the Responses client of one team (a1).

    ``model`` must be the configured model: the adapter stops on any other.
    """
    from agent_framework.openai import OpenAIChatClient
    from openai import AsyncOpenAI

    if model != MODEL:
        raise SystemExit(f"FAULT: requested model {model!r}, the configuration is for {MODEL!r}")
    oa = AsyncOpenAI(
        api_key=os.environ.get(API_KEY_VARIABLE, "adattatore-locale"),
        base_url=base_url,
        max_retries=0,
        http_client=http_client(tape, timeout_s),
    )
    return OpenAIChatClient(model, async_client=oa)
