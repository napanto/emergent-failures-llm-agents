"""Source, deployment, paired assignment and exclusive measurement contracts."""

import subprocess
from pathlib import Path
from typing import Any

import emersight
import httpx
import pytest
from evaluation import handoff_identity as identity
from evaluation.handoff_identity import (
    REQUIRED_SOURCE_FILES,
    DeploymentReceipt,
    EndpointProfile,
    ExecutionContext,
    SourceReceipt,
    endpoint_profile,
    synthetic_manifest_identity,
)
from evaluation.handoff_study import Manifest, Trial
from evaluation.recording import canonical, digest
from evaluation.research_recording import MODEL, LocalBackend
from workloads.handoff_policy import LOCATIONS, static_policy


def manifest_fixture() -> Manifest:
    policies = (
        static_policy("none", ()),
        static_policy("targeted", ("review_handoff",)),
        static_policy("all", LOCATIONS),
    )
    trials = tuple(
        Trial(
            id=f"task{task}-seed{seed}-{policy.name}",
            task_id=f"task{task}",
            deployment_id="synthetic-unit",
            seed=seed,
            condition="control",
            policy=policy,
        )
        for task in range(5)
        for seed in range(10)
        for policy in policies
    )
    return Manifest(
        **synthetic_manifest_identity(),
        phase="development",
        corpus_sha256="0" * 64,
        source_commit="1" * 40,
        order_seed=0,
        development_task_ids=tuple(f"task{i}" for i in range(5)),
        trials=trials,
    )


def source_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[SourceReceipt, Path, Path]:
    repo, library = tmp_path / "compendium", tmp_path / "library"
    snapshots = {}
    for name in REQUIRED_SOURCE_FILES:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture source: " + name)
        snapshots[(repo, name)] = path.read_bytes()
    package = library / "src/emersight"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('"""Fixture library."""\n')
    snapshots[(library, "src/emersight/__init__.py")] = (package / "__init__.py").read_bytes()
    monkeypatch.setattr(emersight, "__file__", str(package / "__init__.py"))
    monkeypatch.setattr(identity, "_revision", lambda root: "1" * 40 if root == repo else "2" * 40)

    def committed(command: list[str], *, cwd: Path) -> bytes:
        assert command[:2] == ["git", "show"]
        return snapshots[(cwd, command[2].split(":", 1)[1])]

    monkeypatch.setattr(subprocess, "check_output", committed)
    receipt = identity.capture_source(repo, library)
    return receipt, repo, library


def test_source_receipt_checks_executed_bytes_committed_blobs_and_imported_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    receipt, repo, library = source_fixture(tmp_path, monkeypatch)
    identity.verify_source(receipt, repo, library)
    (repo / "workloads/handoff.py").write_text("changed after capture")
    with pytest.raises(ValueError, match="source hash differs"):
        identity.verify_source(receipt, repo, library)
    incomplete = receipt.model_copy(update={"compendium_files": {}})
    with pytest.raises(ValueError, match="required collection file set"):
        identity.verify_source(incomplete, repo, library)


def test_source_receipt_cannot_bless_uncommitted_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    receipt, repo, library = source_fixture(tmp_path, monkeypatch)
    path = repo / "workloads/handoff.py"
    path.write_text("new uncommitted source")
    altered = receipt.model_copy(
        update={
            "compendium_files": {
                **receipt.compendium_files,
                "workloads/handoff.py": digest(path.read_text()),
            }
        }
    )
    with pytest.raises(ValueError, match="not the committed blob"):
        identity.verify_source(altered, repo, library)


def deployment_fixture() -> tuple[DeploymentReceipt, dict[str, Any]]:
    properties = {
        "model_alias": MODEL,
        "build_info": "b1-fixture",
        "total_slots": 2,
        "chat_template": "fixture template",
        "default_generation_settings": {"n_ctx": 32768, "params": {"temperature": 0.0}},
    }
    profile = EndpointProfile(
        model_alias=MODEL,
        build_info="b1-fixture",
        context_per_slot=32768,
        total_slots=2,
        chat_template_sha256=digest("fixture template"),
        default_generation_sha256=digest(canonical(properties["default_generation_settings"])),
    )
    deployment = DeploymentReceipt(
        deployment_id="unit-a",
        model_weights_sha256="a" * 64,
        server_binary_sha256="b" * 64,
        server_source_revision="c" * 40,
        driver_version="test-driver",
        asset_probe_sha256="d" * 64,
        endpoint=profile,
    )
    return deployment, properties


def test_endpoint_drift_fails_before_inference_and_lock_excludes_concurrent_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    receipt, repo, library = source_fixture(tmp_path, monkeypatch)
    deployment, properties = deployment_fixture()
    requested = []

    def handle(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path)
        assert request.url.path == "/props"
        return httpx.Response(200, json=properties)

    backend = LocalBackend("http://127.0.0.1:1234", transport=httpx.MockTransport(handle))
    first = ExecutionContext(
        receipt, deployment, repo=repo, library=library, lock_directory=tmp_path / "locks"
    )
    second = ExecutionContext(
        receipt, deployment, repo=repo, library=library, lock_directory=tmp_path / "locks"
    )
    assert endpoint_profile(backend) == deployment.endpoint
    with (
        first.measurement(backend),
        pytest.raises(ValueError, match="already has an owned measurement"),
        second.measurement(backend),
    ):
        pytest.fail("second measurement entered")
    properties["total_slots"] = 1
    with pytest.raises(ValueError, match="properties differ"), first.measurement(backend):
        pytest.fail("drifted endpoint entered")
    assert all(path == "/props" for path in requested)
    backend.close()


def test_manifest_rejects_a_policy_arm_on_another_unit() -> None:
    manifest = manifest_fixture()
    changed = manifest.model_dump(mode="json")
    changed["deployment_receipts"]["second-unit"] = "a" * 64
    changed["trials"][1]["deployment_id"] = "second-unit"
    with pytest.raises(ValueError, match="same declared deployment"):
        Manifest.model_validate(changed)
