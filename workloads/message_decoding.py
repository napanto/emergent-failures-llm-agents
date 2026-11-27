"""Decoding recommended by the model's developer, for the addressed-messages collections.

The pinned study module fixes the decoding of every call (temperature 0.7,
top_k 40, top_p 0.95, max_tokens 512, no min_p, no presence penalty). The
addressed-messages collections use instead the settings that the developer of
Qwen3.6-35B-A3B recommends with the reasoning mode off: temperature 0.7,
top_p 0.80, top_k 20, min_p 0, presence_penalty 1.5, repetition_penalty 1.0,
output length 32,768.

``install(study)`` replaces, in the imported pinned module, the global
``SAMPLING`` (read at call time by the manifest and configuration checks) and
the function ``fact_request`` (which builds the body of every journaled
call), sets the module's ``MAX_OUTPUT_TOKENS`` to 32,768 and the type of the
manifest field ``max_output_tokens`` to ``Literal[32768]``, so the
configuration, the manifest and every request carry the same value and a
manifest with any other cap is rejected. Nothing in the repository is
modified. Every program that validates a manifest of these collections
installs this module first. The request names every sampling parameter: no
value is left to the server's defaults.

On llama.cpp, presence_penalty acts on the last ``repeat_last_n`` tokens
(default 64), not on the whole output as in the developer's library.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

TEMPERATURE = 0.7
TOP_K = 20
TOP_P = 0.8
MIN_P = 0.0
PRESENCE_PENALTY = 1.5
REPEAT_PENALTY = 1.0
MAX_TOKENS = 32768


def install(study: ModuleType) -> dict[str, Any]:
    """Patch the pinned study module in place; return a record of what was installed."""
    from evaluation.handoff_study import Sampling

    clean = Sampling(temperature=TEMPERATURE, top_k=TOP_K, top_p=TOP_P)
    setattr(study, "SAMPLING", clean)  # noqa: B010
    # The manifest model bound the old SAMPLING as its field default when the module was
    # imported; the manifest is built without an explicit sampling, so the default is replaced
    # and the model rebuilt.
    study.DistributedManifest.model_fields["sampling"].default = clean
    setattr(study, "MAX_OUTPUT_TOKENS", MAX_TOKENS)  # noqa: B010
    cap = study.DistributedManifest.model_fields["max_output_tokens"]
    cap.annotation = Literal[32768]
    cap.default = MAX_TOKENS
    study.DistributedManifest.model_rebuild(force=True)

    def fact_request(
        messages: Sequence[Any],
        params: Any,  # noqa: ANN401
        *,
        sampling: Any,  # noqa: ANN401
        cache_prompt: bool,
    ) -> dict[str, Any]:
        """The journaled request of one call with the developer's recommended decoding."""
        if (
            params.temperature != sampling.temperature
            or params.seed is None
            or sampling != clean
            or params.max_tokens != MAX_TOKENS
            or study.MAX_OUTPUT_TOKENS != MAX_TOKENS
        ):
            raise ValueError("call settings differ from the clean decoding protocol")
        return {
            "model": study.MODEL,
            "messages": [m.model_dump() for m in messages],
            "temperature": params.temperature,
            "seed": params.seed,
            "max_tokens": MAX_TOKENS,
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
    return {
        "decoding": "clean-r2",
        "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sampling": clean.model_dump(mode="json"),
        "wire": {
            "max_tokens": MAX_TOKENS,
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
    }
