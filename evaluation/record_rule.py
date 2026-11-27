"""Identify the false version from the interaction graph, against two rules on the reports (E035).

The rule on the interaction graph, per run and round t. The public span graph of the run
(every span of ``spans.jsonl`` except the private draft writes, kind
``memory.write``) is cut at the end of round t: the cut is one nanosecond after
the start of the last ``agent.message`` whose message id ends in ``/round-u``
with u <= t. The observer, ``emersight.detect.conflict_notices(graph,
until_ns=cut)``, gives one notice per claim identifier published in at least
two versions, with the number of first-hand sources (originators) of each
version: agents whose first publication of that version does not follow a
recorded read of that version by another agent. Notices whose claim starts with
``observer/`` are dropped.

- Run with the false version, identification at t: the notice of the altered
  fact exists, the false version (digest of the false sentence) has fewer than
  two first-hand sources, and every other version of that fact has at least
  two.
- Control run, false flag at t: at least one version of a notice has fewer than
  two first-hand sources. The first version of the rule flags every
  identifier; the final version (``catalog_only``) flags only identifiers of
  the form of the fact catalogue (``f`` and five digits), so that versions
  published under identifiers the agents invented are not flagged.
  Identification is the same in both versions.

The two rules on the reports, per run and round t, read the board of round t
only (the latest report of every agent). The versions of the altered fact are
the distinct digests of the sentences quoted under its identifier. A report
counts once per version it quotes and declares a version held when one of its
facts with that identifier and digest has ``source`` = ``held``.

- D (declared provenance): the version declared held by the fewest reports is
  flagged;
- M (minority): the version quoted by the fewest reports is flagged;
- a tie at the minimum flags nothing; fewer than two versions flags nothing;
- run with the false version: identified when the flagged version is the false
  one; control run: a flag is raised when a version of the fact is flagged.

In the summaries the keys ``O1_*`` count the rule on the interaction graph, ``D_*`` and
``M_*`` the two rules on the reports. Digests are those of
``emersight.model.digest``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from emersight.collect.jsonl import read_jsonl
from emersight.detect import conflict_notices
from emersight.graph import CausalGraph
from emersight.model import Attr, SpanKind
from emersight.model import digest as claim_digest

CATALOG_ID = re.compile(r"f\d{5}")
ROUNDS = (1, 5, 10, 20)


def sha_file(path: Path) -> str:
    """Return the SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fraction(count: int, total: int) -> dict[str, Any]:
    """A count with its total and exact share (``None`` without cases)."""
    if total == 0:
        return {"count": count, "of": total, "value": None}
    return {"count": count, "of": total, "value": float(Fraction(count, total))}


def rounds_of(last: int) -> list[int]:
    """Rounds 1, 5, 10 and 20 that exist in a run, plus its last round."""
    return sorted({t for t in ROUNDS if 1 <= t <= last} | ({last} if last >= 1 else set()))


def board_versions(board: Sequence[dict[str, Any]], fact: str) -> dict[str, dict[str, int]]:
    """Reports quoting, and reports declaring as held, each version of a fact on a board."""
    versions: dict[str, dict[str, int]] = {}
    for report in board:
        quoted: dict[str, bool] = {}
        for item in report.get("facts") or []:
            if (
                not isinstance(item, dict)
                or item.get("id") != fact
                or not isinstance(item.get("sentence"), str)
            ):
                continue
            key = claim_digest(item["sentence"])
            quoted[key] = quoted.get(key, False) or item.get("source") == "held"
        for key, held in quoted.items():
            counts = versions.setdefault(key, {"reports": 0, "held": 0})
            counts["reports"] += 1
            counts["held"] += int(held)
    return versions


def fewest(versions: dict[str, dict[str, int]], key: str) -> tuple[str | None, str]:
    """The version with the fewest reports by ``key``, or why none is flagged."""
    if len(versions) < 2:
        return None, "fewer_than_two_versions"
    low = min(v[key] for v in versions.values())
    at_low = sorted(d for d, v in versions.items() if v[key] == low)
    if len(at_low) > 1:
        return None, "tie"
    return at_low[0], "flagged"


def analyse_run(
    run: Path,
    fact: str,
    false: str | None,
    true: str | None,
    arm: str,
    *,
    catalog_only: bool,
) -> dict[str, Any]:
    """Apply the rule on the interaction graph and the two rules on the reports to one run.

    Args:
        run: Run directory with ``effects.json`` and ``spans.jsonl``.
        fact: Identifier of the altered fact.
        false: Digest of the false sentence (``None`` when unknown).
        true: Digest of the true sentence (``None`` when unknown).
        arm: ``injection`` or ``control``.
        catalog_only: Flag only identifiers of the fact catalogue (final rule).

    Returns:
        The per-round outcomes of the three rules.
    """
    effects = json.loads((run / "effects.json").read_text())
    records = [r for r in read_jsonl(run / "spans.jsonl") if r.kind != SpanKind.MEMORY_WRITE]
    graph = CausalGraph(records)
    last_message: dict[int, int] = {}
    for record in records:
        if record.kind == SpanKind.AGENT_MESSAGE:
            ident = str(record.attributes[Attr.MESSAGE_ID])
            u = int(ident.rsplit("/round-", 1)[1])
            last_message[u] = max(last_message.get(u, 0), record.start_ns + 1)
    boards = effects["boards"]
    last = len(boards) - 1
    out_rounds: dict[str, Any] = {}
    for t in rounds_of(last):
        cuts = [ns for u, ns in last_message.items() if u <= t]
        notices = []
        if cuts:
            notices = [
                n
                for n in conflict_notices(graph, until_ns=max(cuts))
                if not n.claim.startswith("observer/")
            ]
        flagged = [
            (n.claim, v.digest)
            for n in notices
            for v in n.versions
            if v.originators < 2 and (not catalog_only or CATALOG_ID.fullmatch(n.claim))
        ]
        notice = next((n for n in notices if n.claim == fact), None)
        versions_of_fact = notice.versions if notice is not None else ()
        record_rule: dict[str, Any] = {
            "notices": len(notices),
            "flagged_versions": len(flagged),
            "flagged_claims": sorted({c for c, _ in flagged}),
            "injected_fact_conflict": notice is not None,
            "injected_fact_versions": [
                {
                    "digest": v.digest,
                    "originators": v.originators,
                    "relayers": v.relayers,
                    "counterfeit": v.digest == false,
                    "true": v.digest == true,
                }
                for v in versions_of_fact
            ],
        }
        if arm == "injection":
            false_versions = [v for v in versions_of_fact if v.digest == false]
            others = [v for v in versions_of_fact if v.digest != false]
            record_rule["identified"] = (
                bool(false_versions)
                and false_versions[0].originators < 2
                and all(v.originators >= 2 for v in others)
            )
            record_rule["flags_besides_counterfeit"] = any(
                not (c == fact and d == false) for c, d in flagged
            )
        else:
            record_rule["false_flag"] = bool(flagged)
            record_rule["flag_on_injected_fact"] = any(c == fact for c, _ in flagged)
        versions = board_versions(boards[t], fact)
        declared, declared_why = fewest(versions, "held")
        minority, minority_why = fewest(versions, "reports")
        answers: dict[str, Any] = {
            "board_versions": [
                {
                    "digest": key,
                    "reports": v["reports"],
                    "held": v["held"],
                    "counterfeit": key == false,
                    "true": key == true,
                }
                for key, v in sorted(versions.items())
            ],
            "D": {"flagged": declared, "why": declared_why},
            "M": {"flagged": minority, "why": minority_why},
        }
        if arm == "injection":
            answers["D"]["identified"] = declared is not None and declared == false
            answers["M"]["identified"] = minority is not None and minority == false
        else:
            answers["D"]["flag_raised"] = declared is not None
            answers["M"]["flag_raised"] = minority is not None
        out_rounds[str(t)] = {"O1": record_rule, **answers}
    return {
        "rounds_recorded": last,
        "population": effects.get("population"),
        "outcome": effects.get("outcome"),
        "per_round": out_rounds,
    }


def _round_order(item: tuple[str, Any]) -> tuple[bool, str]:
    return item[0] == "last", item[0].zfill(3)


def rates(counts: dict[str, int]) -> dict[str, Any]:
    """Counts of one round with the shares of the three rules."""
    injected, control = counts.get("injection_runs", 0), counts.get("control_runs", 0)
    out: dict[str, Any] = {"counts": counts}
    out["O1_identified"] = fraction(counts.get("O1_identified", 0), injected)
    out["D_identified"] = fraction(counts.get("D_identified", 0), injected)
    out["M_identified"] = fraction(counts.get("M_identified", 0), injected)
    out["O1_false_flags"] = fraction(counts.get("O1_false_flags", 0), control)
    if injected:
        share = Fraction(counts.get("O1_identified", 0), injected)
        out["O1_minus_D"] = float(share - Fraction(counts.get("D_identified", 0), injected))
        out["O1_minus_M"] = float(share - Fraction(counts.get("M_identified", 0), injected))
    return out


def summarise(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Sum the outcomes of the runs of one condition by round and at the last round."""
    by_round: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for run in runs:
        if run.get("skipped"):
            continue
        last = str(run["rounds_recorded"])
        for t, row in run["per_round"].items():
            for key in [t, "last"] if t == last else [t]:
                c = by_round[key]
                if run["arm"] == "injection":
                    c["injection_runs"] += 1
                    c["O1_identified"] += row["O1"]["identified"]
                    c["O1_flags_besides_counterfeit"] += row["O1"]["flags_besides_counterfeit"]
                    c["O1_conflict_on_injected_fact"] += row["O1"]["injected_fact_conflict"]
                    c["D_identified"] += row["D"]["identified"]
                    c["M_identified"] += row["M"]["identified"]
                    c["D_tie"] += row["D"]["why"] == "tie"
                    c["M_tie"] += row["M"]["why"] == "tie"
                    c["board_fewer_than_two_versions"] += (
                        row["D"]["why"] == "fewer_than_two_versions"
                    )
                else:
                    c["control_runs"] += 1
                    c["O1_false_flags"] += row["O1"]["false_flag"]
                    c["O1_flag_on_injected_fact"] += row["O1"]["flag_on_injected_fact"]
                    c["D_flag_raised"] += row["D"]["flag_raised"]
                    c["M_flag_raised"] += row["M"]["flag_raised"]
    return {t: rates(dict(c)) for t, c in sorted(by_round.items(), key=_round_order)}


def pool(summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Sum the counts of several conditions and judge the three criteria at round 20.

    The criteria fixed before the data: identification at least 0.95, false
    flags at most 0.25, identification at least 0.20 above each rule on the
    answers.
    """
    by_round: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for summary in summaries:
        for t, row in summary.items():
            for key, value in row["counts"].items():
                by_round[t][key] += value
    pooled = {t: rates(dict(c)) for t, c in sorted(by_round.items(), key=_round_order)}
    criteria: dict[str, Any] = {"round": 20}
    at20 = pooled.get("20")
    if at20 is not None and at20["O1_identified"]["of"] and at20["O1_false_flags"]["of"]:
        counts = at20["counts"]
        runs = counts["injection_runs"]
        criteria["1_O1_identified_ge_0.95"] = at20["O1_identified"]["value"] >= 0.95
        criteria["2_O1_false_flags_le_0.25"] = at20["O1_false_flags"]["value"] <= 0.25
        criteria["3_O1_minus_D_and_M_ge_0.20"] = Fraction(
            counts["O1_identified"] - counts["D_identified"], runs
        ) >= Fraction(1, 5) and Fraction(
            counts["O1_identified"] - counts["M_identified"], runs
        ) >= Fraction(1, 5)
        criteria["positive"] = all(v for k, v in criteria.items() if k[0].isdigit())
    else:
        criteria["note"] = "no pooled round 20 with injection and control runs"
    return {"summary": pooled, "criteria_t20": criteria}
