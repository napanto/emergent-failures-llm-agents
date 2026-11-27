"""Client for OpenAI-compatible chat completion endpoints."""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Any

import httpx

from emersight.replay.messages import Completion, Params, Usage

if TYPE_CHECKING:
    from collections.abc import Sequence

    from emersight.replay.messages import Message

RETRIABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class ModelCallError(RuntimeError):
    """The endpoint did not return a usable completion."""


class OpenAICompatibleModel:
    """A backend speaking the ``/chat/completions`` protocol.

    The same client serves OpenAI, OpenRouter, Anthropic's compatibility
    endpoint, Groq and a local Ollama, which differ only in ``base_url`` and
    in the model name. The API key is read from the environment variable
    named by ``api_key_env`` and never stored in configuration files.

    Transient failures (connection errors and the status codes in
    :data:`RETRIABLE_STATUS`) are retried with exponential back-off.
    """

    def __init__(
        self,
        model: str,
        base_url: str,
        *,
        api_key_env: str | None = "OPENAI_API_KEY",
        timeout: float = 120.0,
        max_attempts: int = 4,
        backoff: float = 1.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        headers = {}
        if api_key_env is not None:
            key = os.environ.get(api_key_env)
            if not key:
                msg = f"environment variable {api_key_env} is not set"
                raise ModelCallError(msg)
            headers["Authorization"] = f"Bearer {key}"
        self._model = model
        self._max_attempts = max_attempts
        self._backoff = backoff
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=timeout,
            transport=transport,
        )

    @property
    def model_id(self) -> str:
        """The model name as sent to the endpoint."""
        return self._model

    def complete(self, messages: Sequence[Message], params: Params | None = None) -> Completion:
        """Call the endpoint.

        Args:
            messages: The prompt, in order.
            params: Sampling parameters.

        Returns:
            The first choice of the response.

        Raises:
            ModelCallError: After the last attempt fails, or on a malformed
                response.
        """
        params = params or Params()
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [message.model_dump() for message in messages],
            "temperature": params.temperature,
            "max_tokens": params.max_tokens,
        }
        if params.seed is not None:
            body["seed"] = params.seed
        last_error: str = ""
        for attempt in range(self._max_attempts):
            if attempt:
                time.sleep(self._backoff * 2 ** (attempt - 1))
            try:
                response = self._client.post("/chat/completions", json=body)
            except httpx.TransportError as error:
                last_error = f"{type(error).__name__}: {error}"
                continue
            if response.status_code in RETRIABLE_STATUS:
                last_error = f"HTTP {response.status_code}"
                continue
            if response.status_code != 200:
                msg = f"HTTP {response.status_code}: {response.text[:200]}"
                raise ModelCallError(msg)
            return _parse(response.json(), self._model)
        msg = f"giving up after {self._max_attempts} attempts: {last_error}"
        raise ModelCallError(msg)

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()


def _parse(payload: object, requested_model: str) -> Completion:
    if not isinstance(payload, dict):
        msg = "malformed response: not a JSON object"
        raise ModelCallError(msg)
    try:
        choice = payload["choices"][0]
        text = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        msg = f"malformed response: {error!r}"
        raise ModelCallError(msg) from error
    if not isinstance(text, str):
        msg = "malformed response: content is not a string"
        raise ModelCallError(msg)
    usage = None
    raw_usage = payload.get("usage")
    if isinstance(raw_usage, dict):
        usage = Usage(
            prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
            completion_tokens=int(raw_usage.get("completion_tokens", 0)),
        )
    model = payload.get("model")
    return Completion(
        text=text,
        model=model if isinstance(model, str) and model else requested_model,
        usage=usage,
        finish_reason=choice.get("finish_reason"),
    )
