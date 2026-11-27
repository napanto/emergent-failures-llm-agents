"""Steering vectors as llama.cpp control vectors: file format, construction and server options.

A steering vector is stored as a llama.cpp *control vector*: a GGUF version 3
file with the metadata ``general.architecture = "controlvector"``,
``controlvector.model_hint`` and ``controlvector.layer_count``, and one
one-dimensional float32 tensor ``direction.<layer>`` per steered layer. The
llama.cpp server adds ``scale * direction`` to the residual stream at the
output of that layer, at every token of the request, prompt included, when it
is started with::

    --control-vector-scaled FILE:SCALE --control-vector-layer-range L L

No vector is ever written into the request body: a steered request is the same
request sent to a server started with these two options.

The module holds the three parts that every vector of the experiments shares:

- the file format (:func:`read`, :func:`encode`, :func:`write`), byte for byte
  that of the files used by the runs;
- the construction of a direction from internal states read at the last token
  of recorded requests (:func:`weighted_mean_difference`), and of a random
  direction of the same norm orthogonal to it (:func:`random_direction`);
- the scale passed to the server for a strength given as a fraction of the mean
  norm of the residual stream (:func:`scale_for_strength`) and the server
  options (:func:`server_options`).
"""

from __future__ import annotations

import hashlib
import math
import struct
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

MAGIC = b"GGUF"
VERSION = 3
ALIGNMENT = 32
ARCHITECTURE = "controlvector"
MODEL_HINT = "qwen35moe"
"""The ``controlvector.model_hint`` of every published vector (Qwen3.6-35B-A3B)."""
N_EMBD = 2048
"""Width of the residual stream of Qwen3.6-35B-A3B (40 layers)."""

# GGUF metadata value types (gguf.h) that a control vector can carry.
U32, I32, F32, BOOL, STRING, U64, I64, F64 = 4, 5, 6, 7, 8, 10, 11, 12
_SCALAR = {U32: "<I", I32: "<i", F32: "<f", BOOL: "<?", U64: "<Q", I64: "<q", F64: "<d"}
_TENSOR_F32 = 0

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class ControlVector:
    """The content of a control-vector file.

    Attributes:
        metadata: ``(key, GGUF type, value)`` in file order.
        directions: The float32 direction of every layer, as Python floats.
    """

    metadata: tuple[tuple[str, int, object], ...]
    directions: Mapping[int, tuple[float, ...]]

    def direction(self, layer: int) -> FloatArray:
        """Return the direction of one layer as a float64 array.

        Raises:
            KeyError: The file has no direction for that layer.
        """
        return np.array(self.directions[layer], dtype=np.float64)


class _Cursor:
    """Sequential little-endian reader over the bytes of a file."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def take(self, fmt: str) -> Any:  # noqa: ANN401 - struct returns untyped values
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.data):
            raise ValueError("truncated GGUF file")
        values = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return values[0] if len(values) == 1 else values

    def string(self) -> str:
        length = int(self.take("<Q"))
        if self.pos + length > len(self.data):
            raise ValueError("truncated GGUF string")
        text = self.data[self.pos : self.pos + length].decode("utf-8")
        self.pos += length
        return text


def parse(data: bytes) -> ControlVector:
    """Parse the bytes of a control-vector file.

    Only what a control vector holds is accepted: GGUF version 3, scalar or
    string metadata, one-dimensional float32 tensors named
    ``direction.<layer>`` with finite values.

    Raises:
        ValueError: Any other content.
    """
    cursor = _Cursor(data)
    if data[:4] != MAGIC:
        raise ValueError("not a GGUF file")
    cursor.pos = 4
    version = cursor.take("<I")
    if version != VERSION:
        raise ValueError(f"GGUF version {version}, only {VERSION} is accepted")
    n_tensors, n_kv = int(cursor.take("<Q")), int(cursor.take("<Q"))
    metadata: list[tuple[str, int, object]] = []
    for _ in range(n_kv):
        key, kind = cursor.string(), int(cursor.take("<I"))
        if kind == STRING:
            value: object = cursor.string()
        elif kind in _SCALAR:
            value = cursor.take(_SCALAR[kind])
        else:
            raise ValueError(f"metadata type {kind} of {key} is not accepted")
        metadata.append((key, kind, value))
    infos: list[tuple[int, int, int]] = []
    for _ in range(n_tensors):
        name, n_dims = cursor.string(), int(cursor.take("<I"))
        dims = [int(cursor.take("<Q")) for _ in range(n_dims)]
        kind, offset = int(cursor.take("<I")), int(cursor.take("<Q"))
        if n_dims != 1 or kind != _TENSOR_F32 or not name.startswith("direction."):
            raise ValueError(f"tensor {name}: only one-dimensional float32 directions are accepted")
        infos.append((int(name.removeprefix("direction.")), dims[0], offset))
    start = (cursor.pos + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
    directions: dict[int, tuple[float, ...]] = {}
    for layer, length, offset in infos:
        low = start + offset
        if low + 4 * length > len(data):
            raise ValueError(f"direction {layer} runs past the end of the file")
        values = array("f")
        values.frombytes(data[low : low + 4 * length])
        if any(not math.isfinite(x) for x in values):
            raise ValueError(f"direction {layer} has a non-finite value")
        if layer in directions:
            raise ValueError(f"direction {layer} twice")
        directions[layer] = tuple(values)
    return ControlVector(tuple(metadata), directions)


def read(path: Path) -> ControlVector:
    """Read a control-vector file (see :func:`parse`)."""
    return parse(path.read_bytes())


def _string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def encode(
    directions: Mapping[int, Sequence[float] | bytes],
    n_embd: int = N_EMBD,
    model_hint: str = MODEL_HINT,
) -> bytes:
    """Return the bytes of a control-vector file, as the runs wrote them.

    Args:
        directions: Layer (at least 1) to its direction, as floats (written as
            float32) or as the little-endian float32 bytes.
        n_embd: Width of the residual stream.
        model_hint: The ``controlvector.model_hint`` metadata.

    Raises:
        ValueError: No layer, a layer below 1, or a direction of another width.
    """
    layers = sorted(directions)
    if not layers or layers[0] < 1:
        raise ValueError("layer indices start at 1")
    head = MAGIC + struct.pack("<IQQ", VERSION, len(layers), 3)
    for key, value in (
        ("general.architecture", ARCHITECTURE),
        ("controlvector.model_hint", model_hint),
    ):
        head += _string(key) + struct.pack("<I", STRING) + _string(value)
    head += _string("controlvector.layer_count") + struct.pack("<Ii", I32, len(layers))
    infos, blobs, offset = b"", [], 0
    for layer in layers:
        given = directions[layer]
        if not isinstance(given, bytes) and len(given) != n_embd:
            raise ValueError("direction length differs from n_embd")
        data = given if isinstance(given, bytes) else struct.pack(f"<{n_embd}f", *given)
        if len(data) != 4 * n_embd:
            raise ValueError("direction length differs from n_embd")
        infos += _string(f"direction.{layer}") + struct.pack(
            "<IQIQ", 1, n_embd, _TENSOR_F32, offset
        )
        blobs.append(data)
        offset += len(data) + (-len(data)) % ALIGNMENT
    body = head + infos
    body += b"\0" * ((-len(body)) % ALIGNMENT)
    for data in blobs:
        body += data + b"\0" * ((-len(data)) % ALIGNMENT)
    return body


def write(path: Path, directions: Mapping[int, Sequence[float] | bytes], **kwargs: Any) -> str:  # noqa: ANN401
    """Write a control-vector file once and return its SHA-256.

    Raises:
        FileExistsError: The file exists already.
    """
    data = encode(directions, **kwargs)
    with path.open("xb") as handle:
        handle.write(data)
    return hashlib.sha256(data).hexdigest()


def float32_bytes(vector: FloatArray) -> bytes:
    """Return a direction as the little-endian float32 bytes that a file stores."""
    return np.asarray(vector, dtype="<f4").tobytes()


def weighted_mean_difference(
    states: FloatArray, labels: Sequence[bool] | npt.NDArray[np.bool_], groups: Sequence[object]
) -> FloatArray:
    """Difference of class means within groups, averaged with weights ``n1 n0 / (n1 + n0)``.

    ``v = sum_g w_g (mean_{y=1,g}(h) - mean_{y=0,g}(h)) / sum_g w_g``: the
    contrastive construction of every vector of the thesis. A group is a
    question (the vector against the false version), a question and a round
    class (the vector against the invitation) or a whole construction half (the
    vectors of the sandbox, one group). Groups with one class only have weight
    zero.

    Args:
        states: Internal states, one row per recorded request (``n x d``), at
            one layer.
        labels: ``True`` for the requests that end with the behaviour the
            vector points to.
        groups: The group of every row.

    Raises:
        ValueError: Shapes differ, or no group has both classes.
    """
    matrix = np.asarray(states, dtype=np.float64)
    flags = np.asarray(labels, dtype=bool)
    if matrix.ndim != 2 or len(flags) != len(matrix) or len(groups) != len(matrix):
        raise ValueError("states, labels and groups must describe the same rows")
    total = np.zeros(matrix.shape[1])
    weight = 0.0
    for group in sorted(set(groups), key=repr):
        member = np.array([g == group for g in groups])
        ones, zeros = matrix[member & flags], matrix[member & ~flags]
        if len(ones) == 0 or len(zeros) == 0:
            continue
        w = len(ones) * len(zeros) / (len(ones) + len(zeros))
        total += w * (ones.mean(axis=0) - zeros.mean(axis=0))
        weight += w
    if weight == 0:
        raise ValueError("no group with both classes")
    return total / weight


def random_direction(
    seed: int, against: Sequence[FloatArray], norm: float, n_embd: int = N_EMBD
) -> FloatArray:
    """A standard normal draw made orthogonal to some directions and brought to a norm.

    The draw is ``numpy.random.default_rng(seed).standard_normal(n_embd)``; it
    is made orthogonal, by Gram-Schmidt, to the span of ``against`` and scaled
    to ``norm``. It is the control of every comparison with a random direction:
    same layer, same norm, same strength.

    Args:
        seed: Seed of the generator.
        against: The directions to be orthogonal to (any norm).
        norm: Norm of the result.
        n_embd: Width of the residual stream.
    """
    draw: FloatArray = np.random.default_rng(seed).standard_normal(n_embd)
    basis: list[FloatArray] = []
    for vector in against:
        unit = np.asarray(vector, dtype=np.float64).copy()
        for b in basis:
            unit -= (unit @ b) * b
        length = float(np.linalg.norm(unit))
        if length > 0:
            basis.append(unit / length)
    for b in basis:
        draw -= (draw @ b) * b
    return draw * (norm / float(np.linalg.norm(draw)))


def scale_for_strength(strength: float, mean_residual_norm: float, file_norm: float) -> float:
    """Server scale that adds a vector of norm ``strength * mean_residual_norm``.

    Args:
        strength: The norm of the added vector as a fraction of the mean norm
            of the residual stream at the layer (0.4 or 0.8 in the thesis).
        mean_residual_norm: Mean norm of the residual stream at the layer over
            the construction requests.
        file_norm: Norm of the direction stored in the file.
    """
    return strength * mean_residual_norm / file_norm


def server_options(path: Path, scale: float, layer: int) -> list[str]:
    """The llama-server options that add ``scale`` times the file's direction at ``layer``."""
    return [
        "--control-vector-scaled",
        f"{path}:{scale!r}",
        "--control-vector-layer-range",
        str(layer),
        str(layer),
    ]
