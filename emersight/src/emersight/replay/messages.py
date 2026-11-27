"""Requests to and completions from chat models."""

from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant"]


class Message(BaseModel):
    """One message of a chat prompt."""

    model_config = ConfigDict(frozen=True)

    role: Role
    content: str


class Params(BaseModel):
    """Sampling parameters of a model call.

    The defaults ask for deterministic decoding; backends that ignore the
    seed still get the same request key, so replay stays exact.
    """

    model_config = ConfigDict(frozen=True)

    temperature: float = 0.0
    max_tokens: int = Field(default=1024, gt=0)
    seed: int | None = None


class Request(BaseModel):
    """A complete, hashable model call: model, prompt and parameters."""

    model_config = ConfigDict(frozen=True)

    model: str
    messages: tuple[Message, ...]
    params: Params = Params()

    def key(self) -> str:
        """Content address of the request.

        Returns:
            The SHA-256 hex digest of the canonical JSON serialisation.
        """
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()


class Usage(BaseModel):
    """Token counts reported by a backend."""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int
    completion_tokens: int


class Completion(BaseModel):
    """The answer to a request."""

    model_config = ConfigDict(frozen=True)

    text: str
    model: str
    usage: Usage | None = None
    finish_reason: str | None = None
    cached: bool = False
