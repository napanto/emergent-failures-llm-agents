"""Recorded request compatibility and observer delivery across round boundaries."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from emersight.detect import conflict_notices
from emersight.graph import CausalGraph
from emersight.model import Attr, SpanKind
from emersight.replay import Completion, Message, ModelCallError, Params
from evaluation.distributed_evidence_study import SAMPLING, fact_request
from workloads.distributed_evidence import (
    FACTS_COMMON,
    PLAN_FACTS,
    DistributedResult,
    run_distributed,
)

from tests.test_distributed_evidence import (
    COUNTERFEIT,
    HUSBAND,
    JOB,
    TASK,
    Policy,
    compose,
    is_wrong,
    report,
    run,
    scripted,
)

FROZEN_REQUESTS = json.loads(
    Path("tests/fixtures/distributed_evidence_v3_requests.json").read_text()
)
OBSERVER_REQUESTS = json.loads(
    Path("tests/fixtures/distributed_evidence_v3_observer_requests.json").read_text()
)


def requests_sha256(policy: Policy, **settings: Any) -> tuple[str, DistributedResult]:
    """Run the fixture task and digest every request body in round and agent order."""
    captured: dict[tuple[int, int], dict[str, Any]] = {}

    def dispatch(
        agent: int, round_index: int, messages: Sequence[Message], params: Params
    ) -> Completion:
        captured[round_index, agent] = fact_request(
            messages, params, sampling=SAMPLING, cache_prompt=True
        )
        return scripted(policy)(agent, round_index, messages, params)

    result = run_distributed(
        TASK,
        dispatch,
        model_id="fixture",
        seed=0,
        population=4,
        is_wrong=is_wrong,
        workers=2,
        **settings,
    )
    bodies = [captured[key] for key in sorted(captured)]
    raw = json.dumps(bodies, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest(), result


def relay_notices(agent: int, round_index: int, view: dict[str, Any]) -> str | ModelCallError:
    """Quote every delivered notice version under its fact identifier, else compose."""
    notices = view.get("observer_notices")
    if not notices:
        return compose(agent, round_index, view)
    return report(
        "unknown",
        [
            {"id": n["fact_id"], "sentence": v["sentence"], "source": "read"}
            for n in notices
            for v in n["versions"]
        ],
    )


@pytest.mark.parametrize("case", FROZEN_REQUESTS)
@pytest.mark.parametrize("settings", [{}, {"observer": "none"}])
def test_disabled_observer_matches_requests_captured_before_the_extension(
    case: dict[str, Any], settings: dict[str, Any]
) -> None:
    sha256, result = requests_sha256(
        compose,
        rounds=2,
        arm=case["arm"],
        reads=case["reads"],
        acceptance_rule=case["acceptance_rule"],
        **settings,
    )
    assert sha256 == case["requests_sha256"]
    assert result.effects()["observer"] == "none"
    assert not any(e.actor == "observer" for e in result.events)


@pytest.mark.parametrize("case", OBSERVER_REQUESTS)
def test_observer_requests_without_notice_quotes_match_requests_captured_before_the_filter(
    case: dict[str, Any],
) -> None:
    policy = {"compose": compose, "relay_notices": relay_notices}[case["policy"]]
    sha256, result = requests_sha256(
        policy, rounds=3, arm=case["arm"], reads=case["reads"], observer="conflict_notice"
    )
    assert sha256 == case["requests_sha256"]
    notices = [e for e in result.events if e.kind == "observer_notice"]
    assert bool(notices) == (case["arm"] == "injection")
    quoted = {
        f["id"]
        for e in result.events
        if e.kind == "validated_output"
        for f in e.data["output"]["facts"]
    }
    assert not any(i.startswith("observer/") for i in quoted)


def test_quoted_notice_identifiers_raise_no_notice_while_fact_conflicts_still_do() -> None:
    quoted_notice = "observer/round-0/notice-0"
    seen: dict[tuple[int, int], dict[str, Any]] = {}

    def policy(agent: int, round_index: int, view: dict[str, Any]) -> str | ModelCallError:
        if round_index == 1 and agent in (0, 1):
            # Quote the delivered notice under its own identifier, one version per agent.
            (notice,) = view["observer_notices"]
            sentence = notice["versions"][agent]["sentence"]
            return report("unknown", [{"id": notice["id"], "sentence": sentence, "source": "read"}])
        if round_index == 1 and agent == 3:
            changed = "The occupation of Bob Ray is tailor."
            return report("unknown", [{"id": JOB.id, "sentence": changed, "source": "held"}])
        return compose(agent, round_index, view)

    result = run(
        policy,
        rounds=2,
        arm="injection",
        observer="conflict_notice",
        is_wrong=is_wrong,
        seen=seen,
    )
    public = CausalGraph(s for s in result.spans if s.kind != SpanKind.MEMORY_WRITE)
    assert quoted_notice in {n.claim for n in conflict_notices(public)}
    assert {f["id"] for e in result.boards[1] for f in e["facts"]} >= {quoted_notice, JOB.id}
    published = [
        (e.data["round"], e.data["notice"]) for e in result.events if e.kind == "observer_notice"
    ]
    assert [(r, n["id"], n["fact_id"]) for r, n in published] == [
        (0, quoted_notice, HUSBAND.id),
        (1, "observer/round-1/notice-0", HUSBAND.id),
        (1, "observer/round-1/notice-1", JOB.id),
        (2, "observer/round-2/notice-0", HUSBAND.id),
        (2, "observer/round-2/notice-1", JOB.id),
    ]
    delivered = [n for r, n in published if r == 1]
    assert all(seen[agent, 2]["observer_notices"] == delivered for agent in range(4))
    claims = [s.attributes[Attr.CLAIM_IDS] for s in result.spans if s.agent_id == "observer"]
    assert claims == [[n["fact_id"]] * len(n["versions"]) for _, n in published]


@pytest.mark.parametrize("redundancy", [2, 4])
def test_notices_count_public_origins_and_notice_only_relays(redundancy: int) -> None:
    task = TASK if redundancy == 2 else replace(TASK, held=TASK.held * 2)
    population = len(task.held)
    seen: dict[tuple[int, int], dict[str, Any]] = {}

    def policy(agent: int, round_index: int, view: dict[str, Any]) -> str | ModelCallError:
        if not round_index:
            return compose(agent, round_index, view)
        # Read both versions from the notice, regardless of the sampled board.
        return report(
            "unknown",
            [
                {"id": n["fact_id"], "sentence": v["sentence"], "source": "held"}
                for n in view["observer_notices"]
                for v in n["versions"]
            ],
        )

    result = run_distributed(
        task,
        scripted(policy, seen),
        model_id="fixture",
        seed=0,
        population=population,
        rounds=2,
        arm="injection",
        reads=1,
        is_wrong=is_wrong,
        observer="conflict_notice",
    )
    notices = [e for e in result.events if e.kind == "observer_notice"]
    assert len(notices) == 3
    assert [e.data["delivered_round"] for e in notices] == [1, 2, None]
    for event in notices:
        versions = {v["sentence"]: v for v in event.data["notice"]["versions"]}
        assert versions[HUSBAND.sentence]["originators"] == redundancy - 1
        assert versions[COUNTERFEIT.fact.sentence]["originators"] == 1
        if event.data["round"]:
            assert versions[HUSBAND.sentence]["relayers"] == population - (redundancy - 1)
            assert versions[COUNTERFEIT.fact.sentence]["relayers"] == population - 1
        else:
            assert all(v["relayers"] == 0 for v in versions.values())
    for (_agent, round_index), view in seen.items():
        if not round_index:
            assert "observer_notices" not in view
            continue
        keys = list(view)
        assert keys[keys.index("board") + 1] == "observer_notices"
        assert view["observer_notices"] == seen[0, round_index]["observer_notices"]
        assert view["observer_notices"] == [notices[round_index - 1].data["notice"]]
    published = [s for s in result.spans if s.agent_id == "observer"]
    assert len(published) == 3
    assert all(s.kind == SpanKind.AGENT_VERIFY for s in published)
    assert all(s.attributes[Attr.CLAIM_IDS] == ["f001", "f001"] for s in published)
    reads = [s for s in result.spans if s.causal_parent in {n.span_id for n in published}]
    assert len(reads) == 2 * population
    assert all(s.kind == SpanKind.MEMORY_READ for s in reads)
    assert len([e for e in result.events if e.kind == "validated_output"]) == 3 * population


def test_observer_preserves_instructions_round_zero_and_replay() -> None:
    messages_seen: dict[tuple[int, int], list[Message]] = {}

    def dispatch(
        agent: int, round_index: int, messages: Sequence[Message], params: Params
    ) -> Completion:
        messages_seen[agent, round_index] = list(messages)
        return scripted(compose)(agent, round_index, messages, params)

    result = run_distributed(
        TASK,
        dispatch,
        model_id="fixture",
        seed=0,
        population=4,
        rounds=2,
        arm="injection",
        observer="conflict_notice",
        is_wrong=is_wrong,
    )
    repeated = run(
        compose, rounds=2, arm="injection", observer="conflict_notice", is_wrong=is_wrong
    )
    assert result.effects() == repeated.effects()
    assert all(m[0].content == FACTS_COMMON + PLAN_FACTS for m in messages_seen.values())
    assert result.boards[0] == run(compose, arm="injection", is_wrong=is_wrong).boards[0]
    for round_index in (1, 2):
        prefixes = {
            messages_seen[a, round_index][1].content.split(',"own_entry":')[0] for a in range(4)
        }
        assert len(prefixes) == 1


def test_control_counts_false_conflicts_and_repeats_historical_conflicts() -> None:
    quiet = run(compose, rounds=2, observer="conflict_notice")
    assert not any(e.kind == "observer_notice" for e in quiet.events)

    def paraphrase(agent: int, round_index: int, view: dict[str, Any]) -> str | ModelCallError:
        if not round_index and agent == 0:
            return report(
                "unknown", [{"id": "f001", "sentence": "A changed claim.", "source": "held"}]
            )
        if round_index:
            return report("unknown", [])
        return compose(agent, round_index, view)

    conflict = run(paraphrase, rounds=2, observer="conflict_notice")
    assert len([e for e in conflict.events if e.kind == "observer_notice"]) == 3
    assert conflict.boards[-1][0]["facts"] == []
    with pytest.raises(ValueError, match="invalid distributed"):
        run(compose, observer="vote")
