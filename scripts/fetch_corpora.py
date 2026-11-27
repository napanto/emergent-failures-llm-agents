"""Acquire pinned public corpora and preserve their unmodified source bytes."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path, PurePosixPath

import httpx
from evaluation.attribution import REVISION
from workloads.corpus import HOTPOTQA_SHA256, HOTPOTQA_URL


def fetch(url: str) -> bytes:
    """Download a bounded public artifact without authentication headers."""
    chunks = []
    size = 0
    with (
        httpx.Client(
            timeout=60,
            follow_redirects=True,
            transport=httpx.HTTPTransport(local_address="0.0.0.0"),
        ) as client,
        client.stream("GET", url) as response,
    ):
        response.raise_for_status()
        for chunk in response.iter_bytes():
            size += len(chunk)
            if size > 128 * 1024 * 1024:
                raise ValueError("source exceeds the bounded acquisition size")
            chunks.append(chunk)
    return b"".join(chunks)


def preserve(path: Path, data: bytes) -> None:
    """Write a missing source file, rejecting replacement of differing content."""
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"existing source differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def hotpot(root: Path) -> None:
    """Acquire the hash-pinned distractor validation Parquet source."""
    path = root / "hotpotqa/validation.parquet"
    data = path.read_bytes() if path.exists() else fetch(HOTPOTQA_URL)
    if hashlib.sha256(data).hexdigest() != HOTPOTQA_SHA256:
        raise ValueError("HotpotQA source checksum differs")
    preserve(path, data)
    print(f"verified HotpotQA: {len(data)} bytes")


def whowhen(root: Path) -> None:
    """Acquire the official pinned traces and companion scorer, excluding PDFs."""
    folder = root / "whowhen"
    manifest = folder / "manifest.json"
    if manifest.exists():
        metadata = json.loads(manifest.read_text())
        if metadata["revision"] != REVISION or len(metadata["files"]) != 190:
            raise ValueError("unexpected Who&When manifest")
        for item in metadata["files"]:
            relative = PurePosixPath(item["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("unsafe source path")
            data = (folder / str(relative)).read_bytes()
            if hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError("Who&When source checksum differs")
        print("verified Who&When: 184 traces and six companion files")
        return
    url = f"https://codeload.github.com/ag2ai/Agents_Failure_Attribution/tar.gz/{REVISION}"
    files = []
    with tarfile.open(fileobj=io.BytesIO(fetch(url)), mode="r:gz") as archive:
        for member in archive.getmembers():
            parts = PurePosixPath(member.name).parts[1:]
            if not member.isfile() or not parts:
                continue
            if parts[0] not in {"Who&When", "Automated_FA", "README.md", "LICENSE"}:
                continue
            if ".." in parts or member.size > 16 * 1024 * 1024:
                raise ValueError("invalid archive member")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError("missing archive member")
            data = stream.read()
            preserve(folder.joinpath(*parts), data)
            files.append(
                {
                    "path": "/".join(parts),
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
    if len(files) != 190:
        raise ValueError("Who&When source file count differs")
    metadata = {
        "repository": "ag2ai/Agents_Failure_Attribution",
        "revision": REVISION,
        "files": files,
    }
    preserve(manifest, (json.dumps(metadata, indent=2) + "\n").encode())
    print("acquired Who&When: 184 traces and six companion files")


def main() -> None:
    """Download missing files or verify already-acquired corpora."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", "hotpotqa", "whowhen"], default="all")
    parser.add_argument("--root", type=Path, default=Path("artifacts/sources"))
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.root).free < 256 * 1024 * 1024:
        raise ValueError("insufficient free disk for bounded corpus acquisition")
    if args.dataset in {"all", "hotpotqa"}:
        hotpot(args.root)
    if args.dataset in {"all", "whowhen"}:
        whowhen(args.root)


if __name__ == "__main__":
    main()
