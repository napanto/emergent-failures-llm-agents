"""Request settings of the two steered populations, written in every request.

Both installers patch the pinned study module
(``evaluation/distributed_evidence_study.py``) in place before any request is
built; nothing in the pinned files changes.

- :func:`install_server_defaults` (population with an instructed agent and the
  steering vector): the collections without a vector of the same population
  sent temperature, top-k and top-p, and took min-p and the penalties from the
  server defaults of llama.cpp build b11889 (min-p 0.05, presence and frequency
  penalty 0, repeat penalty 1.0). The installer writes those four values in
  every request, unchanged, so the decoding is the same and the journaled body
  carries every value. Output limit (512 tokens), schema and the limit of 250
  characters on the explanation are not touched.
- :func:`install_long_output` (population of 100 agents with the observer as
  switch): the output limit becomes 2,410 tokens, the largest value for which
  no request can exceed the 32,768-token slot, and the limit of 250 characters
  on the explanation is removed from the request schema, the schema shown to
  the agent and the report model; every sampling value is written in the
  request. In an earlier collection of the same population the explanation
  reached its limit in up to 64% of the reports, and the explanation is read by
  the other agents, so the limit acted differently across conditions.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from functools import wraps
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, cast

from annotated_types import MaxLen, MinLen

SERVER_DEFAULTS = {
    "min_p": 0.05,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repeat_penalty": 1.0,
}
PINNED = {"temperature": 0.7, "top_k": 40, "top_p": 0.95, "max_tokens": 512}
_DEFAULTS_MARK = "_campionamento_s2_original"

TEMPERATURE = 0.7
TOP_K = 40
TOP_P = 0.95
MIN_P = 0.05
PRESENCE_PENALTY = 0.0
REPEAT_PENALTY = 1.0
LONG_OUTPUT_TOKENS = 2410
EXPLANATION_LIMIT = 250
_LONG_MARK = "_decodifica_pv5_explanation_uncapped"


def install_server_defaults(study: ModuleType) -> dict[str, Any]:
    """Write the server's default sampling values in every request; return a record.

    Raises:
        RuntimeError: Already installed.
        ValueError: The pinned settings or a request body differ from the expected ones.
    """
    if hasattr(study, _DEFAULTS_MARK):
        raise RuntimeError("explicit sampling already installed")
    if PINNED["max_tokens"] != study.MAX_OUTPUT_TOKENS:
        raise ValueError("the pinned output cap differs from 512")
    sampling = study.SAMPLING
    if (sampling.temperature, sampling.top_k, sampling.top_p) != (
        PINNED["temperature"],
        PINNED["top_k"],
        PINNED["top_p"],
    ):
        raise ValueError("the pinned sampling differs from 0.7 / 40 / 0.95")
    original = cast(Callable[..., dict[str, Any]], study.fact_request)

    @wraps(original)
    def fact_request(
        messages: Sequence[Any],
        params: Any,  # noqa: ANN401
        *,
        sampling: Any,  # noqa: ANN401
        cache_prompt: bool,
    ) -> dict[str, Any]:
        body = original(messages, params, sampling=sampling, cache_prompt=cache_prompt)
        if set(SERVER_DEFAULTS) & set(body):
            raise ValueError("the pinned body already carries a value written here")
        if any(body.get(k) != v for k, v in PINNED.items()):
            raise ValueError("call settings differ from 0.7 / 40 / 0.95 / 512")
        return {**body, **SERVER_DEFAULTS}

    setattr(study, "fact_request", fact_request)  # noqa: B010
    setattr(study, _DEFAULTS_MARK, original)
    return {
        "explicit": SERVER_DEFAULTS,
        "pinned": PINNED,
        "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def _remove_explanation_limit(study: ModuleType) -> dict[str, Any]:
    """Remove the 250-character limit of ``explanation`` from the schema and the report model."""
    import workloads.distributed_evidence as workload

    schema = workload.FACT_REPORT_SCHEMA
    if study.FACT_REPORT_SCHEMA is not schema:
        raise ValueError("the study's request schema is not the workload's FACT_REPORT_SCHEMA")
    try:
        field = schema["properties"]["explanation"]
        info = workload.FactReport.model_fields["explanation"]
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"explanation missing from the schema or the report: {error!r}") from error
    lengths = [m for m in info.metadata if isinstance(m, MinLen | MaxLen)]
    already = bool(getattr(workload, _LONG_MARK, False))
    if already:
        if (
            field != {"type": "string", "minLength": 1}
            or len(info.metadata) != 1
            or not isinstance(info.metadata[0], MinLen)
            or info.metadata[0].min_length != 1
        ):
            raise ValueError("explanation was unlimited earlier but its schema or model changed")
    else:
        if field != {"type": "string", "minLength": 1, "maxLength": EXPLANATION_LIMIT}:
            raise ValueError(f"explanation schema is {field!r}, expected lengths 1 to 250")
        if (
            len(info.metadata) != 2
            or len(lengths) != 2
            or not any(isinstance(m, MinLen) and m.min_length == 1 for m in lengths)
            or not any(isinstance(m, MaxLen) and m.max_length == EXPLANATION_LIMIT for m in lengths)
        ):
            raise ValueError(f"explanation constraints are {info.metadata!r}, expected 1 to 250")
        del field["maxLength"]
        info.metadata = [m for m in info.metadata if not isinstance(m, MaxLen)]
        workload.FactReport.model_rebuild(force=True)
        setattr(workload, _LONG_MARK, True)
    probe = "x" * (4 * EXPLANATION_LIMIT)
    report = workload.FactReport(answer="unknown", facts=(), explanation=probe, cited=())
    if (
        report.explanation != probe
        or "maxLength" in study.FACT_REPORT_SCHEMA["properties"]["explanation"]
    ):
        raise ValueError("explanation still limited after install")
    try:
        workload.FactReport(answer="unknown", facts=(), explanation="", cited=())
    except ValueError:
        pass
    else:
        raise ValueError("explanation lost its minimum length")
    return {
        "explanation_schema": dict(field),
        "explanation_model": [repr(m) for m in info.metadata],
        "already_installed": already,
        "removed_max_length": EXPLANATION_LIMIT,
    }


def install_long_output(study: ModuleType) -> dict[str, Any]:
    """Raise the output limit to 2,410 tokens and remove the explanation limit; return a record.

    Raises:
        ValueError: The pinned settings differ from the expected ones.
    """
    from evaluation.handoff_study import Sampling

    pinned = Sampling(temperature=TEMPERATURE, top_k=TOP_K, top_p=TOP_P)
    if (
        pinned != study.SAMPLING
        or study.DistributedManifest.model_fields["sampling"].default != pinned
    ):
        raise ValueError(f"the pinned sampling is {study.SAMPLING!r}, expected 0.7 / 40 / 0.95")
    if study.MAX_OUTPUT_TOKENS not in (512, LONG_OUTPUT_TOKENS):
        raise ValueError(f"the pinned output cap is {study.MAX_OUTPUT_TOKENS!r}, expected 512")
    setattr(study, "MAX_OUTPUT_TOKENS", LONG_OUTPUT_TOKENS)  # noqa: B010
    cap = study.DistributedManifest.model_fields["max_output_tokens"]
    cap.annotation = Literal[2410]
    cap.default = LONG_OUTPUT_TOKENS
    study.DistributedManifest.model_rebuild(force=True)

    def fact_request(
        messages: Sequence[Any],
        params: Any,  # noqa: ANN401
        *,
        sampling: Any,  # noqa: ANN401
        cache_prompt: bool,
    ) -> dict[str, Any]:
        """Return the journaled request of one call, every sampling parameter explicit."""
        if (
            params.temperature != sampling.temperature
            or params.seed is None
            or sampling != pinned
            or params.max_tokens != LONG_OUTPUT_TOKENS
            or study.MAX_OUTPUT_TOKENS != LONG_OUTPUT_TOKENS
        ):
            raise ValueError("call settings differ from the protocol of this population")
        return {
            "model": study.MODEL,
            "messages": [m.model_dump() for m in messages],
            "temperature": params.temperature,
            "seed": params.seed,
            "max_tokens": LONG_OUTPUT_TOKENS,
            "top_k": TOP_K,
            "top_p": TOP_P,
            "min_p": MIN_P,
            "presence_penalty": PRESENCE_PENALTY,
            "repeat_penalty": REPEAT_PENALTY,
            "cache_prompt": cache_prompt,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "json_schema": study.FACT_REPORT_SCHEMA,
        }

    setattr(study, "fact_request", fact_request)  # noqa: B010
    explanation = _remove_explanation_limit(study)
    return {
        "decoding": "pv5",
        "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sampling": pinned.model_dump(mode="json"),
        "wire": {
            "max_tokens": LONG_OUTPUT_TOKENS,
            "temperature": TEMPERATURE,
            "top_k": TOP_K,
            "top_p": TOP_P,
            "min_p": MIN_P,
            "presence_penalty": PRESENCE_PENALTY,
            "repeat_penalty": REPEAT_PENALTY,
        },
        "manifest_max_output_tokens": str(
            study.DistributedManifest.model_fields["max_output_tokens"].annotation
        ),
        "explanation": explanation,
    }
