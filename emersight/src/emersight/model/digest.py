"""Compact digests of payloads.

Spans never carry the payload itself, only a digest: enough to tell two
payloads apart, to link a value read to the value written, and to find
near-identical calls, at a fixed cost per span.
"""

from __future__ import annotations

import hashlib
import json

DIGEST_LENGTH = 16


def normalise_text(text: str) -> str:
    """Canonical form of a text payload.

    Args:
        text: The payload.

    Returns:
        The text case-folded with whitespace runs collapsed, so that
        formatting differences do not change the digest.
    """
    return " ".join(text.split()).casefold()


def digest(payload: object) -> str:
    """Digest of any JSON-representable payload.

    Args:
        payload: A string, which is normalised first, or any object that
            ``json.dumps`` can serialise with ``default=str``.

    Returns:
        The first :data:`DIGEST_LENGTH` hexadecimal digits of the SHA-256 of
        the canonical serialisation.
    """
    if isinstance(payload, str):
        canonical = normalise_text(payload)
    else:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:DIGEST_LENGTH]
