"""The linear classifier that switches the steering vector on, call by call.

A logistic regression on the residual stream at the layer of the vector
(layer 21 of Qwen3.6-35B-A3B), read at the last position of the request
followed by the fixed opening of the answer. Its score is

``sum_j weights[j] * ((x[j] - mean[j]) * inverse_sd[j]) + intercept``

and the vector is added to the call when the score exceeds the threshold. It
was trained on development questions to separate the requests in which the
agent has the facts that the answer needs from those in which a fact is
missing; the parameters are in
``experiments/e054-activation-steering/classifier/linear-classifier.json``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class LinearClassifier:
    """The frozen parameters of the classifier."""

    layer: int
    mean: tuple[float, ...]
    inverse_sd: tuple[float, ...]
    weights: tuple[float, ...]
    intercept: float
    threshold: float

    def score(self, state: Sequence[float] | npt.NDArray[np.float64]) -> float:
        """Return the score of one internal state.

        Raises:
            ValueError: The state has another width.
        """
        x = np.asarray(state, dtype=np.float64)
        if x.shape != (len(self.weights),):
            raise ValueError(f"a state of width {len(self.weights)} is expected")
        standardized = (x - np.asarray(self.mean)) * np.asarray(self.inverse_sd)
        return float(np.asarray(self.weights) @ standardized + self.intercept)

    def switched_on(self, state: Sequence[float] | npt.NDArray[np.float64]) -> bool:
        """Whether the vector is added to the call whose internal state is ``state``."""
        return self.score(state) > self.threshold


def load(path: Path) -> LinearClassifier:
    """Read the classifier file.

    Raises:
        ValueError: The arrays have different widths or a width other than ``width``.
    """
    raw = json.loads(path.read_text())
    width = int(raw["width"])
    arrays = {key: tuple(float(v) for v in raw[key]) for key in ("mean", "inverse_sd", "weights")}
    if any(len(values) != width for values in arrays.values()):
        raise ValueError("the parameter arrays do not have the declared width")
    return LinearClassifier(
        layer=int(raw["layer"]),
        mean=arrays["mean"],
        inverse_sd=arrays["inverse_sd"],
        weights=arrays["weights"],
        intercept=float(raw["intercept"]),
        threshold=float(raw["threshold"]),
    )
