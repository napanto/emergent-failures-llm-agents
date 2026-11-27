"""Leakage-resistant selection of previously unused Who&When question groups."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from evaluation.attribution import AttributionCase, load_cases, select_pilot
from evaluation.recording import canonical, digest


def select_validation(
    root: Path, per_stratum: int = 15
) -> tuple[tuple[AttributionCase, ...], dict[str, object]]:
    """Exclude prior exposures and group by both source question ID and text."""
    cases = load_cases(root)
    parent = {c.id: c.id for c in cases}

    def find(case_id: str) -> str:
        while parent[case_id] != case_id:
            parent[case_id] = parent[parent[case_id]]
            case_id = parent[case_id]
        return case_id

    seen: dict[tuple[str, str], str] = {}
    for case in cases:
        source = json.loads((root / "Who&When" / case.id).read_text())
        identity = str(source["question_ID"])
        normalized = " ".join(case.question.split()).casefold()
        for key in (("id", identity), ("text", normalized)):
            if key in seen:
                parent[find(case.id)] = find(seen[key])
            else:
                seen[key] = case.id
    groups: dict[str, list[str]] = defaultdict(list)
    for case in cases:
        groups[find(case.id)].append(case.id)
    group_ids = {
        case_id: digest(canonical(sorted(members)))
        for members in groups.values()
        for case_id in members
    }
    prior = {c.id for c in select_pilot(cases)} | {
        "Algorithm-Generated/1.json",
        "Hand-Crafted/1.json",
    }
    exposed = {group_ids[case_id] for case_id in prior}
    inconsistent = {group_ids[c.id] for c in cases if not c.consistent}
    excluded = exposed | inconsistent
    used = set(excluded)
    selected = []
    for stratum in ("Hand-Crafted", "Algorithm-Generated"):
        candidates = [c for c in cases if c.stratum == stratum and c.consistent]
        candidates.sort(key=lambda c: (digest("e006-holdout-v1:" + group_ids[c.id]), c.id))
        count = 0
        for case in candidates:
            group = group_ids[case.id]
            if group in used:
                continue
            selected.append(case)
            used.add(group)
            count += 1
            if count == per_stratum:
                break
        if count != per_stratum:
            raise ValueError("not enough unexposed independent groups")
    audit: dict[str, object] = {
        "source_cases": len(cases),
        "question_groups": len(groups),
        "previously_exposed_groups": len(exposed),
        "inconsistent_label_groups": len(inconsistent),
        "excluded_groups": sorted(excluded),
        "prior_cases": sorted(prior),
        "selected": [
            {
                "case": c.id,
                "group": group_ids[c.id],
                "stratum": c.stratum,
                "source_sha256": c.source_sha256,
            }
            for c in selected
        ],
    }
    return tuple(selected), audit
