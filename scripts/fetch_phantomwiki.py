"""Acquire the hash-pinned PhantomWiki text corpora and preserve their source bytes."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

from scripts.fetch_corpora import fetch, preserve
from workloads.phantomwiki import UNIVERSES


def acquire(root: Path, name: str) -> None:
    """Download a missing universe or verify the stored one against its pinned hash."""
    url, digest = UNIVERSES[name]
    path = root / "phantomwiki" / f"{name}.parquet"
    data = path.read_bytes() if path.exists() else fetch(url)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"PhantomWiki source checksum differs: {name}")
    preserve(path, data)
    print(f"verified PhantomWiki {name}: {len(data)} bytes")


def main() -> None:
    """Acquire or verify one universe or all pinned universes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe", choices=["all", *UNIVERSES], default="all")
    parser.add_argument("--root", type=Path, default=Path("artifacts/sources"))
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.root).free < 64 * 1024 * 1024:
        raise ValueError("insufficient free disk for bounded corpus acquisition")
    for name in UNIVERSES if args.universe == "all" else [args.universe]:
        acquire(args.root, name)


if __name__ == "__main__":
    main()
