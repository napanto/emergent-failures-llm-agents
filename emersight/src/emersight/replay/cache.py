"""Content-addressed cache of model calls."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from emersight.replay.messages import Completion, Params, Request

if TYPE_CHECKING:
    from collections.abc import Sequence

    from emersight.replay.messages import Message
    from emersight.replay.model import ChatModel


class CacheMissError(LookupError):
    """A request was not in the cache while replay was mandatory."""


class Entry(BaseModel):
    """What the cache stores for one request: the request itself and its answer.

    Storing the request makes every cache file self-describing and auditable.
    """

    model_config = ConfigDict(frozen=True)

    request: Request
    completion: Completion


class Cache:
    """One JSON file per request under a directory, addressed by request key."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def path(self, request: Request) -> Path:
        """Location of the entry for a request.

        Args:
            request: The call.

        Returns:
            The file path, whether or not it exists.
        """
        key = request.key()
        return self.root / key[:2] / f"{key}.json"

    def get(self, request: Request) -> Completion | None:
        """Look a request up.

        Args:
            request: The call.

        Returns:
            The stored completion, or ``None``.
        """
        path = self.path(request)
        if not path.exists():
            return None
        entry = Entry.model_validate_json(path.read_text(encoding="utf-8"))
        return entry.completion

    def put(self, request: Request, completion: Completion) -> None:
        """Store the answer to a request, replacing any previous one.

        Args:
            request: The call.
            completion: Its answer.
        """
        path = self.path(request)
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = Entry(request=request, completion=completion.model_copy(update={"cached": False}))
        path.write_text(entry.model_dump_json(indent=2) + "\n", encoding="utf-8")

    def __len__(self) -> int:
        return sum(1 for _ in self.root.glob("*/*.json")) if self.root.exists() else 0


class CachedModel:
    """Record-and-replay wrapper around a backend.

    In record mode a miss calls the backend and stores the answer; in
    replay-only mode a miss raises :class:`CacheMissError`, so that a run which
    cannot be replayed fails instead of silently calling a model.
    """

    def __init__(self, inner: ChatModel, cache: Cache, *, replay_only: bool = False) -> None:
        self._inner = inner
        self._cache = cache
        self._replay_only = replay_only
        self.hits = 0
        self.misses = 0

    @property
    def model_id(self) -> str:
        """The wrapped backend's identifier."""
        return self._inner.model_id

    def complete(self, messages: Sequence[Message], params: Params | None = None) -> Completion:
        """Answer from the cache, or from the backend and then the cache.

        Args:
            messages: The prompt, in order.
            params: Sampling parameters, part of the cache key.

        Returns:
            The completion, marked ``cached`` when it came from the cache.

        Raises:
            CacheMissError: In replay-only mode, when the request is not cached.
        """
        request = Request(model=self.model_id, messages=tuple(messages), params=params or Params())
        stored = self._cache.get(request)
        if stored is not None:
            self.hits += 1
            return stored.model_copy(update={"cached": True})
        if self._replay_only:
            raise CacheMissError(request.key())
        self.misses += 1
        completion = self._inner.complete(messages, params)
        self._cache.put(request, completion)
        return completion
