"""Ask the model channel which model it serves, before a run.

The kit's ``kit.MODEL`` is only the label the harness *sends*; llama-server answers whatever it has
loaded. A run served by another model would otherwise be recorded under the requested label. This
module calls exactly ``GET <base_url>/models`` (``/v1/models``: with ``/v1/chat/completions`` the
only
routes the model proxy lets through) and returns what the channel says it serves: the model ids and,
when present, llama-server's ``meta`` (parameters, size, training context) and ``models[]`` entries
(name, file). Nothing is sent but the GET; no key is held (the proxy adds it).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

META_FIELDS = ("n_params", "size", "n_ctx_train", "n_vocab", "n_embd", "vocab_type")
MODEL_FIELDS = ("name", "model", "modified_at", "size", "digest", "details")


def query_channel(base_url: str, *, timeout: float = 20.0) -> dict[str, Any]:
    """``GET <base_url>/models``. Returns ``ok``, ``url``, ``ids``, ``info`` (or ``errore``)."""
    url = base_url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, method="GET"), timeout=timeout
        ) as r:
            body = json.loads(r.read().decode("utf-8", errors="replace") or "{}")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return {"ok": False, "url": url, "ids": [], "info": [], "errore": repr(exc)[:300]}
    data = body.get("data") if isinstance(body, dict) else None
    ids: list[str] = []
    info: list[dict[str, Any]] = []
    for d in data or []:
        if isinstance(d, dict) and d.get("id"):
            ids.append(str(d["id"]))
            entry: dict[str, Any] = {"id": d["id"], "owned_by": d.get("owned_by")}
            meta = d.get("meta")
            if isinstance(meta, dict):
                entry["meta"] = {k: meta[k] for k in META_FIELDS if k in meta}
            info.append(entry)
    for m in (body.get("models") or []) if isinstance(body, dict) else []:
        if isinstance(m, dict):
            info.append({"models_entry": {k: m[k] for k in MODEL_FIELDS if k in m}})
    if not ids:
        return {
            "ok": False,
            "url": url,
            "ids": [],
            "info": info,
            "errore": "nessun modello nella risposta di /v1/models",
        }
    return {"ok": True, "url": url, "ids": ids, "info": info}


def compare(requested: str, answer: dict[str, Any]) -> tuple[bool, str]:
    """Whether the served model is the requested one (exact id match, case-insensitive)."""
    if not answer.get("ok"):
        return (
            False,
            f"canale del modello non raggiungibile o senza modelli: {answer.get('errore')}",
        )
    served_items = [i.lower() for i in answer["ids"]]
    if requested.lower() in served_items:
        return True, "modello servito uguale a quello richiesto"
    return False, f"modello servito {answer['ids']} diverso da quello richiesto {requested!r}"
