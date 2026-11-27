"""Opt-in storage of the payloads behind the digests.

Spans carry digests, never content. Two consumers need the content anyway:
a judge that classifies a flagged episode must read what the agents said,
and a reviewer of a run wants to see it. The payload store keeps that
material outside the span stream, addressed by the digest that is already
on the span, so that a run recorded without it is still complete for the
graph, the detectors and the ablation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from emersight.model import Attr
from emersight.model.digest import digest

if TYPE_CHECKING:
    from emersight.model import SpanRecord


class PayloadStore:
    """One JSON file per distinct payload under a directory, named by digest.

    A text payload is stored as it was, not normalised; any other payload is
    stored as the JSON its digest was computed from.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def path(self, key: str) -> Path:
        """Location of the file for a digest, whether or not it exists."""
        return self.root / key[:2] / f"{key}.json"

    def put(self, payload: object) -> str:
        """Store a payload, once per distinct content.

        Args:
            payload: A string or any object ``json.dumps`` accepts with
                ``default=str``.

        Returns:
            The payload's digest, the same value the span carries.
        """
        key = digest(payload)
        path = self.path(key)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            entry = {"digest": key, "payload": payload}
            path.write_text(json.dumps(entry, default=str, indent=2) + "\n", encoding="utf-8")
        return key

    def get(self, key: str) -> Any | None:  # noqa: ANN401
        """The payload behind a digest, or ``None`` if it was not captured."""
        path = self.path(key)
        if not path.exists():
            return None
        entry = json.loads(path.read_text(encoding="utf-8"))
        return entry["payload"]

    def resolve(self, record: SpanRecord) -> dict[str, Any]:
        """The payloads a span refers to, by attribute.

        Args:
            record: A span with a ``digest`` or ``digest.in`` attribute.

        Returns:
            A mapping from the attribute name to the payload, for the
            attributes present on the span whose payload was captured.
        """
        found: dict[str, Any] = {}
        for attribute in (Attr.DIGEST_IN, Attr.DIGEST):
            key = record.attributes.get(attribute)
            if isinstance(key, str):
                payload = self.get(key)
                if payload is not None:
                    found[attribute] = payload
        return found

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self.path(key).exists()

    def __len__(self) -> int:
        return sum(1 for _ in self.root.glob("*/*.json")) if self.root.exists() else 0


def capture(store: PayloadStore | None, payload: object) -> str:
    """Digest a payload, storing it when a store is given.

    Args:
        store: The payload store, or ``None`` when content is not captured.
        payload: The payload.

    Returns:
        The digest, identical either way.
    """
    return digest(payload) if store is None else store.put(payload)
