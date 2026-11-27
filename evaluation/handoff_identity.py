"""Executed-source and deployment receipts for bounded, exclusive measurement."""

from __future__ import annotations

import fcntl
import hashlib
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import emersight
from pydantic import BaseModel, ConfigDict, Field

from evaluation.recording import canonical, digest
from evaluation.research_recording import MODEL, LocalBackend

REQUIRED_SOURCE_FILES = (
    "workloads/handoff.py",
    "workloads/handoff_policy.py",
    "workloads/corpus.py",
    "workloads/research.py",
    "workloads/research_ag2.py",
    "workloads/research_observation.py",
    "evaluation/handoff_study.py",
    "evaluation/handoff_identity.py",
    "evaluation/research_recording.py",
    "evaluation/recording.py",
    "evaluation/task_metrics.py",
    "experiments/e015-handoff-synchronization/run.py",
    "pyproject.toml",
    "uv.lock",
)


class SourceReceipt(BaseModel):
    """Hashes of committed collection sources and the imported library package."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    source_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    library_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    compendium_files: dict[str, str]
    library_files: dict[str, str]


class EndpointProfile(BaseModel):
    """Stable endpoint properties without filesystem paths or host identities."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    model_alias: str
    build_info: str
    context_per_slot: int = Field(gt=0)
    total_slots: int = Field(gt=0)
    chat_template_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    default_generation_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class DeploymentReceipt(BaseModel):
    """Private asset/probe evidence bound to an opaque measurement unit."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    deployment_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    model_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    server_binary_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    server_source_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    driver_version: str = Field(min_length=1)
    asset_probe_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    endpoint: EndpointProfile


class ExecutionIdentity(BaseModel):
    """Only opaque provenance is copied from private receipts into result rows."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    source_receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    deployment_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    deployment_receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    verification: Literal["live", "synthetic"]


def receipt_hash(receipt: BaseModel) -> str:
    """Hash canonical receipt content, independent of JSON whitespace."""
    return digest(canonical(receipt.model_dump(mode="json")))


def _file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _revision(root: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def capture_source(repo: Path, library: Path) -> SourceReceipt:
    """Capture only a committed collection implementation and library package."""
    source = SourceReceipt(
        source_commit=_revision(repo),
        library_commit=_revision(library),
        compendium_files={name: _file_hash(repo / name) for name in REQUIRED_SOURCE_FILES},
        library_files={
            str(path.relative_to(library)): _file_hash(path)
            for path in sorted((library / "src/emersight").rglob("*.py"))
        },
    )
    verify_source(source, repo, library)
    return source


def verify_source(receipt: SourceReceipt, repo: Path, library: Path) -> None:
    """Verify executed bytes against hashes and committed blobs before dispatch."""
    if _revision(repo) != receipt.source_commit or _revision(library) != receipt.library_commit:
        raise ValueError("runtime checkout revision differs from the source receipt")
    if set(receipt.compendium_files) != set(REQUIRED_SOURCE_FILES):
        raise ValueError("source receipt omits or changes the required collection file set")
    imported = Path(emersight.__file__).resolve().parent
    if imported != (library / "src/emersight").resolve():
        raise ValueError("imported library differs from the declared source checkout")
    library_paths = {str(path.relative_to(library)) for path in imported.rglob("*.py")}
    if set(receipt.library_files) != library_paths:
        raise ValueError("source receipt omits imported library files")
    for root, revision, hashes in (
        (repo, receipt.source_commit, receipt.compendium_files),
        (library, receipt.library_commit, receipt.library_files),
    ):
        for name, expected in hashes.items():
            target = (root / name).resolve()
            if not target.is_relative_to(root.resolve()) or _file_hash(target) != expected:
                raise ValueError("executed source hash differs: " + name)
            committed = subprocess.check_output(["git", "show", revision + ":" + name], cwd=root)
            if hashlib.sha256(committed).hexdigest() != expected:
                raise ValueError("executed source is not the committed blob: " + name)


def endpoint_profile(backend: LocalBackend) -> EndpointProfile:
    """Probe stable live properties; weights and driver need the separate asset receipt."""
    response = backend.client.get("/props")
    response.raise_for_status()
    properties = response.json()
    settings = properties["default_generation_settings"]
    return EndpointProfile(
        model_alias=properties["model_alias"],
        build_info=properties["build_info"],
        context_per_slot=settings["n_ctx"],
        total_slots=properties["total_slots"],
        chat_template_sha256=digest(properties["chat_template"]),
        default_generation_sha256=digest(canonical(settings)),
    )


class ExecutionContext:
    """A verified source/deployment pairing and an exclusive measurement lock."""

    def __init__(
        self,
        source: SourceReceipt,
        deployment: DeploymentReceipt,
        *,
        repo: Path,
        library: Path,
        lock_directory: Path,
    ) -> None:
        self.source = source
        self.deployment = deployment
        self.repo = repo.resolve()
        self.library = library.resolve()
        self.lock_directory = lock_directory
        self.identity = ExecutionIdentity(
            source_receipt_sha256=receipt_hash(source),
            deployment_id=deployment.deployment_id,
            deployment_receipt_sha256=receipt_hash(deployment),
            verification="live",
        )

    @contextmanager
    def measurement(self, backend: LocalBackend | None) -> Iterator[None]:
        """Fail on source drift, endpoint drift or another owned measurement."""
        self.lock_directory.mkdir(parents=True, exist_ok=True)
        path = self.lock_directory / (self.identity.deployment_id + ".lock")
        with path.open("a") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("deployment already has an owned measurement") from error
            try:
                verify_source(self.source, self.repo, self.library)
                if backend is not None:
                    actual = endpoint_profile(backend)
                    if actual != self.deployment.endpoint or actual.model_alias != MODEL:
                        raise ValueError("live endpoint properties differ from the frozen receipt")
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


class SyntheticExecution:
    """Explicit fixture provenance for mocked calls; the CLI rejects this mode."""

    def __init__(self, deployment_id: str = "synthetic-unit") -> None:
        self.identity = ExecutionIdentity(
            source_receipt_sha256=digest("synthetic source"),
            deployment_id=deployment_id,
            deployment_receipt_sha256=digest("synthetic deployment:" + deployment_id),
            verification="synthetic",
        )

    @contextmanager
    def measurement(self, backend: LocalBackend | None) -> Iterator[None]:
        """Allow deterministic tests without claiming a real deployment probe."""
        yield


def synthetic_manifest_identity() -> dict[str, Any]:
    """Return explicit manifest provenance used only by synthetic fixtures."""
    identity = SyntheticExecution().identity
    return {
        "source_receipt_sha256": identity.source_receipt_sha256,
        "deployment_receipts": {identity.deployment_id: identity.deployment_receipt_sha256},
    }
