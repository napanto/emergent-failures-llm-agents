"""Control-vector files, construction helpers and server options, on the published vectors."""

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from workloads import control_vector as cv

VECTORS = Path("experiments/e054-activation-steering/vectors")


def published() -> list[Path]:
    return sorted(VECTORS.glob("*/*.gguf"))


def test_manifest_lists_every_published_vector() -> None:
    lines = (VECTORS / "MANIFEST.sha256").read_text().splitlines()
    listed = {name: digest for digest, name in (line.split("  ") for line in lines)}
    assert sorted(listed) == [str(p.relative_to(VECTORS)) for p in published()]
    for path in published():
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest() == listed[str(path.relative_to(VECTORS))]
        )
        assert path.stat().st_size == 8416


@pytest.mark.parametrize("path", published(), ids=lambda p: str(p.relative_to(VECTORS)))
def test_every_published_vector_round_trips_byte_for_byte(path: Path) -> None:
    data = path.read_bytes()
    vector = cv.parse(data)
    assert [key for key, _, _ in vector.metadata] == [
        "general.architecture",
        "controlvector.model_hint",
        "controlvector.layer_count",
    ]
    assert vector.metadata[0][2] == "controlvector"
    assert vector.metadata[1][2] == cv.MODEL_HINT
    (layer,) = vector.directions
    assert len(vector.directions[layer]) == cv.N_EMBD
    assert cv.encode({layer: vector.directions[layer]}) == data
    assert cv.encode({layer: cv.float32_bytes(vector.direction(layer))}) == data


def test_layers_and_norms_of_the_published_vectors() -> None:
    def norm(name: str, layer: int) -> float:
        return float(np.linalg.norm(cv.read(VECTORS / name).direction(layer)))

    assert norm("false-version/vector-l21.gguf", 21) == pytest.approx(0.2858953514626541, rel=1e-6)
    assert norm("false-version/random-l21.gguf", 21) == pytest.approx(0.2858953514626541, rel=1e-6)
    for layer in (21, 27):
        assert norm(f"invitation/vector-l{layer}.gguf", layer) == pytest.approx(1.0, rel=1e-6)
        assert norm(f"invitation/random-l{layer}.gguf", layer) == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize(
    ("vector", "random", "layer"),
    [
        ("false-version/vector-l21.gguf", "false-version/random-l21.gguf", 21),
        ("invitation/vector-l21.gguf", "invitation/random-l21.gguf", 21),
        ("invitation/vector-l27.gguf", "invitation/random-l27.gguf", 27),
        ("sandbox/E1-l27.gguf", "sandbox/random-l27.gguf", 27),
        ("sandbox/E2-l15.gguf", "sandbox/random-l15.gguf", 15),
    ],
)
def test_random_directions_are_orthogonal_and_of_equal_norm(
    vector: str, random: str, layer: int
) -> None:
    v = cv.read(VECTORS / vector).direction(layer)
    r = cv.read(VECTORS / random).direction(layer)
    assert abs(float(v @ r) / float(np.linalg.norm(v) * np.linalg.norm(r))) < 1e-6
    assert float(np.linalg.norm(r)) == pytest.approx(float(np.linalg.norm(v)), rel=1e-6)


def test_sandbox_random_directions_are_rebuilt_byte_for_byte() -> None:
    def direction(name: str, layer: int) -> np.ndarray:
        return cv.read(VECTORS / name).direction(layer)

    e1, e3, v = (
        direction(n, 27)
        for n in ("sandbox/E1-l27.gguf", "sandbox/E3-l27.gguf", "invitation/vector-l27.gguf")
    )
    rebuilt = cv.random_direction(20261125 + 1000 * 1 + 27, [e1, e3, v], float(np.linalg.norm(e1)))
    assert (
        cv.encode({27: cv.float32_bytes(rebuilt)})
        == (VECTORS / "sandbox/random-l27.gguf").read_bytes()
    )
    e2 = direction("sandbox/E2-l15.gguf", 15)
    rebuilt = cv.random_direction(20261125 + 1000 * 2 + 15, [e2], float(np.linalg.norm(e2)))
    assert (
        cv.encode({15: cv.float32_bytes(rebuilt)})
        == (VECTORS / "sandbox/random-l15.gguf").read_bytes()
    )


@pytest.mark.parametrize(
    ("vector", "random", "layer", "seed"),
    [
        ("false-version/vector-l21.gguf", "false-version/random-l21.gguf", 21, 20261110),
        ("invitation/vector-l21.gguf", "invitation/random-l21.gguf", 21, 20261124 + 21),
        ("invitation/vector-l27.gguf", "invitation/random-l27.gguf", 27, 20261124 + 27),
    ],
)
def test_other_random_directions_follow_their_seed(
    vector: str, random: str, layer: int, seed: int
) -> None:
    # The runs made these from the float64 vector before it was written as
    # float32; from the stored float32 vector the draw agrees to float32 precision.
    v = cv.read(VECTORS / vector).direction(layer)
    stored = cv.read(VECTORS / random).direction(layer)
    rebuilt = cv.random_direction(seed, [v], float(np.linalg.norm(v)))
    cosine = float(rebuilt @ stored) / float(np.linalg.norm(rebuilt) * np.linalg.norm(stored))
    assert cosine > 1 - 1e-9


def test_sandbox_scales_follow_the_rule() -> None:
    table = json.loads((VECTORS / "vectors.json").read_text())["sandbox"]
    files = table["files"]
    for code, entry in table["judged"].items():
        if code.startswith("C-"):
            continue
        family = entry["configuration"].split("-")[0]
        layer = entry["layer"]
        norm = float(
            np.linalg.norm(cv.read(VECTORS / files[f"{family}-l{layer}"]).direction(layer))
        )
        expected = cv.scale_for_strength(
            entry["strength"], table["mean_residual_norm"][str(layer)], norm
        )
        assert round(expected, 6) == entry["scale"]


def test_invitation_scales_follow_the_mean_residual_norm() -> None:
    table = json.loads((VECTORS / "vectors.json").read_text())["invitation"]
    for code, scale in table["scales"].items():
        layer = "27" if code[1:3] == "27" else "21"
        strength = int(code.split("-")[1]) / 10
        assert (
            round(cv.scale_for_strength(strength, table["mean_residual_norm"][layer], 1.0), 6)
            == scale
        )


def test_weighted_mean_difference_weights_groups_by_their_balance() -> None:
    states = np.array([[1.0, 0.0], [3.0, 0.0], [0.0, 2.0], [0.0, 0.0], [5.0, 5.0]])
    labels = [True, False, True, False, True]
    groups = ["a", "a", "b", "b", "c"]
    # a: difference (-2, 0), weight 1/2; b: difference (0, 2), weight 1/2; c: one class, weight 0.
    assert cv.weighted_mean_difference(states, labels, groups).tolist() == [-1.0, 1.0]
    with pytest.raises(ValueError, match="no group"):
        cv.weighted_mean_difference(states[4:], [True], ["c"])


def test_random_direction_is_orthogonal_to_every_direction_given() -> None:
    rng = np.random.default_rng(1)
    against = [rng.standard_normal(16), rng.standard_normal(16)]
    draw = cv.random_direction(7, against, 3.0, n_embd=16)
    assert float(np.linalg.norm(draw)) == pytest.approx(3.0)
    for vector in against:
        assert abs(float(draw @ vector)) < 1e-9


def test_server_options() -> None:
    assert cv.server_options(Path("v.gguf"), 2.713251, 27) == [
        "--control-vector-scaled",
        "v.gguf:2.713251",
        "--control-vector-layer-range",
        "27",
        "27",
    ]


def test_write_refuses_an_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "v.gguf"
    digest = cv.write(target, {3: [0.5] * 4}, n_embd=4)
    assert digest == hashlib.sha256(target.read_bytes()).hexdigest()
    assert cv.read(target).directions == {3: (0.5, 0.5, 0.5, 0.5)}
    with pytest.raises(FileExistsError):
        cv.write(target, {3: [0.5] * 4}, n_embd=4)


def test_parse_refuses_what_is_not_a_control_vector() -> None:
    with pytest.raises(ValueError, match="not a GGUF"):
        cv.parse(b"NOPE" + bytes(40))
    with pytest.raises(ValueError, match="version"):
        cv.parse(b"GGUF" + struct.pack("<IQQ", 2, 0, 0))
    data = bytearray(cv.encode({1: [float("nan"), 0.0]}, n_embd=2))
    with pytest.raises(ValueError, match="non-finite"):
        cv.parse(bytes(data))
    with pytest.raises(ValueError, match="layer indices"):
        cv.encode({0: [0.0, 0.0]}, n_embd=2)
    with pytest.raises(ValueError, match="length"):
        cv.encode({1: [0.0]}, n_embd=2)
