"""The published linear classifier: shape, scoring and the switch."""

import json
from pathlib import Path

import numpy as np
import pytest
from workloads import steering_classifier as sc

FILE = Path("experiments/e054-activation-steering/classifier/linear-classifier.json")


def test_published_classifier_shape() -> None:
    classifier = sc.load(FILE)
    assert classifier.layer == 21
    assert len(classifier.weights) == len(classifier.mean) == len(classifier.inverse_sd) == 2048
    assert classifier.threshold == pytest.approx(-0.957196969847141)
    raw = json.loads(FILE.read_text())
    assert raw["recorded_file_sha256"] == (
        "99fac34fa69a0ff7de9d8042d54a31a218606cf55a2f759c26ef98fdaef1c3bf"
    )
    assert raw["training"]["requests"] == 171


def test_score_at_the_mean_is_the_intercept() -> None:
    classifier = sc.load(FILE)
    assert classifier.score(np.array(classifier.mean)) == pytest.approx(classifier.intercept)
    # The intercept is above the threshold: a state at the training mean switches the vector on.
    assert classifier.switched_on(np.array(classifier.mean))


def test_score_moves_along_the_weights() -> None:
    classifier = sc.load(FILE)
    mean = np.array(classifier.mean)
    step = np.array(classifier.weights) / np.array(classifier.inverse_sd)
    far = mean - 100 * step
    assert classifier.score(far) < classifier.threshold
    assert not classifier.switched_on(far)


def test_wrong_width_is_refused(tmp_path: Path) -> None:
    classifier = sc.load(FILE)
    with pytest.raises(ValueError, match="width"):
        classifier.score([0.0, 1.0])
    raw = json.loads(FILE.read_text())
    raw["weights"] = raw["weights"][:-1]
    broken = tmp_path / "c.json"
    broken.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="width"):
        sc.load(broken)
