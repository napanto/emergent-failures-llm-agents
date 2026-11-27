#!/usr/bin/env python3
"""Download open-access PDFs for the bibliography and verify arXiv identifiers.

For every entry of a BibTeX file that carries an arXiv ``eprint``, the script
asks the arXiv API for the record, compares the title it serves with the one
in the bibliography, and downloads the PDF as ``<out>/<bibkey>.pdf`` unless it
is already there. ``--metadata-source abstract`` uses the bibliographic
metadata on arXiv's official abstract pages if the Atom API is unavailable.
Entries without an arXiv identifier are listed for manual
retrieval (publisher sites, library proxy). PDFs are copyrighted material and
are written outside the repository by default.

Requires only the standard library.
"""

from __future__ import annotations

import argparse
import difflib
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

USER_AGENT = "emersight-fetch-papers/0.1 (https://github.com/napanto/emersight)"
ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_PDF = "https://arxiv.org/pdf/"
ARXIV_ABSTRACT = "https://arxiv.org/abs/"
ATOM = {"a": "http://www.w3.org/2005/Atom"}
TITLE_SIMILARITY = 0.85


@dataclass
class Entry:
    """A BibTeX entry reduced to the fields this script needs."""

    key: str
    kind: str
    fields: dict[str, str] = field(default_factory=dict)

    @property
    def arxiv_id(self) -> str | None:
        """The bare arXiv identifier, if the entry has one."""
        eprint = self.fields.get("eprint")
        eprint_type = (
            self.fields.get("eprinttype") or self.fields.get("archiveprefix") or ""
        ).lower()
        if eprint and (eprint_type == "arxiv" or re.match(r"^\d{4}\.\d{4,5}", eprint)):
            return re.sub(r"v\d+$", "", eprint.strip())
        return None


def _split_fields(body: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    i = 0
    while i < len(body):
        match = re.compile(r"\s*([A-Za-z][\w-]*)\s*=\s*").match(body, i)
        if not match:
            break
        name = match.group(1).lower()
        i = match.end()
        if i < len(body) and body[i] in '{"':
            opener = body[i]
            depth = 0
            j = i
            while j < len(body):
                ch = body[j]
                if opener == "{":
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            break
                elif ch == '"' and j > i:
                    break
                j += 1
            value = body[i + 1 : j]
            i = j + 1
        else:
            end = body.find(",", i)
            end = len(body) if end < 0 else end
            value = body[i:end]
            i = end
        fields[name] = " ".join(value.split())
        comma = body.find(",", i)
        i = len(body) if comma < 0 else comma + 1
    return fields


def parse_bib(text: str) -> list[Entry]:
    """Parse the subset of BibTeX used in this repository."""
    entries: list[Entry] = []
    for match in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        kind = match.group(1).lower()
        if kind in {"comment", "preamble", "string"}:
            continue
        depth = 1
        j = match.end()
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        entries.append(Entry(match.group(2), kind, _split_fields(text[match.end() : j - 1])))
    return entries


def _normalise(title: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", title.lower().replace("{", "").replace("}", "")).strip()


class _AbstractMetadata(HTMLParser):
    """Read the bibliographic fields published on an arXiv abstract page."""

    def __init__(self) -> None:
        super().__init__()
        self.fields: dict[str, str] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "meta":
            return
        attributes = dict(attrs)
        name = attributes.get("name") or attributes.get("property")
        content = attributes.get("content")
        if name in {"citation_title", "citation_arxiv_id", "og:url"} and content:
            self.fields[name] = content


def abstract_record(identifier: str) -> tuple[str, str]:
    """Verify an identifier and title using arXiv's own abstract metadata.

    Args:
        identifier: Bare arXiv identifier to retrieve.

    Returns:
        Versioned identifier and title from the abstract page.

    Raises:
        ValueError: The response lacks complete metadata or names another paper.
    """
    request = urllib.request.Request(
        f"{ARXIV_ABSTRACT}{identifier}", headers={"User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        page = response.read().decode("utf-8")
    parser = _AbstractMetadata()
    parser.feed(page)
    fields = parser.fields
    title = " ".join(fields.get("citation_title", "").split())
    canonical = fields.get("og:url", "")
    versioned = canonical.rsplit("/", 1)[-1]
    if (
        not title
        or fields.get("citation_arxiv_id") != identifier
        or not re.fullmatch(re.escape(identifier) + r"v[1-9]\d*", versioned)
        or urllib.parse.urlparse(canonical).hostname != "arxiv.org"
    ):
        msg = f"incomplete or mismatched arXiv abstract metadata for {identifier}"
        raise ValueError(msg)
    return versioned, title


def arxiv_records(ids: list[str], *, metadata_source: str = "api") -> dict[str, tuple[str, str]]:
    """Return ``{bare_id: (versioned_id, title)}`` from arXiv metadata.

    Args:
        ids: Bare arXiv identifiers to verify.
        metadata_source: ``api`` for the Atom API, or ``abstract`` for the
            official abstract pages when the API is unavailable.

    Returns:
        Verified identifiers and titles. Abstract requests are spaced apart.
    """
    records: dict[str, tuple[str, str]] = {}
    if metadata_source == "abstract":
        for index, identifier in enumerate(dict.fromkeys(ids)):
            if index:
                time.sleep(3)
            records[identifier] = abstract_record(identifier)
        return records
    if metadata_source != "api":
        msg = f"unknown metadata source: {metadata_source}"
        raise ValueError(msg)
    for start in range(0, len(ids), 50):
        chunk = ids[start : start + 50]
        query = urllib.parse.urlencode({"id_list": ",".join(chunk), "max_results": len(chunk)})
        request = urllib.request.Request(f"{ARXIV_API}?{query}", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            root = ET.fromstring(response.read())
        for item in root.findall("a:entry", ATOM):
            versioned = (item.findtext("a:id", "", ATOM)).rsplit("/", 1)[-1]
            title = " ".join((item.findtext("a:title", "", ATOM)).split())
            records[re.sub(r"v\d+$", "", versioned)] = (versioned, title)
        if start + 50 < len(ids):
            time.sleep(3)
    return records


def download(url: str, target: Path) -> None:
    """Stream ``url`` into ``target``."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response, target.open("wb") as out:
        while chunk := response.read(1 << 16):
            out.write(chunk)


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bib", type=Path, default=Path("bibliography/references.bib"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(os.environ.get("PAPERS_DIR", "../papers")),
        help="directory for PDFs (default: $PAPERS_DIR or ../papers)",
    )
    parser.add_argument("--delay", type=float, default=3.0, help="seconds between downloads")
    parser.add_argument("--dry-run", action="store_true", help="verify only, download nothing")
    parser.add_argument(
        "--metadata-source",
        choices=("api", "abstract"),
        default="api",
        help="official arXiv metadata source (abstract pages if the API is unavailable)",
    )
    args = parser.parse_args(argv)

    entries = parse_bib(args.bib.read_text(encoding="utf-8"))
    arxiv_entries = [e for e in entries if e.arxiv_id]
    records = arxiv_records(
        [e.arxiv_id for e in arxiv_entries if e.arxiv_id], metadata_source=args.metadata_source
    )
    if not args.dry_run:
        args.out.mkdir(parents=True, exist_ok=True)

    mismatches = 0
    for entry in arxiv_entries:
        assert entry.arxiv_id is not None
        record = records.get(entry.arxiv_id)
        if record is None:
            print(f"MISSING   {entry.key:28s} arXiv:{entry.arxiv_id} not found")
            mismatches += 1
            continue
        versioned, served_title = record
        similarity = difflib.SequenceMatcher(
            None, _normalise(entry.fields.get("title", "")), _normalise(served_title)
        ).ratio()
        if similarity < TITLE_SIMILARITY:
            print(
                f"MISMATCH  {entry.key:28s} arXiv:{versioned} serves "
                f"'{served_title}' (similarity {similarity:.2f})"
            )
            mismatches += 1
            continue
        target = args.out / f"{entry.key}.pdf"
        if target.exists():
            print(f"present   {entry.key:28s} arXiv:{versioned}")
        elif args.dry_run:
            print(f"verified  {entry.key:28s} arXiv:{versioned}")
        else:
            download(f"{ARXIV_PDF}{versioned}", target)
            print(f"fetched   {entry.key:28s} arXiv:{versioned} -> {target}")
            time.sleep(args.delay)

    for entry in entries:
        if entry.arxiv_id:
            continue
        locator = entry.fields.get("doi")
        locator = f"https://doi.org/{locator}" if locator else entry.fields.get("url", "")
        target = args.out / f"{entry.key}.pdf"
        state = "present " if target.exists() else "manual  "
        print(f"{state}  {entry.key:28s} {locator}")

    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
