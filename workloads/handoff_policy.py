"""Bounded, auditable synchronization proposals independent of outcome labels."""

from __future__ import annotations

import hashlib
import json
import random
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Location = Literal["research_handoff", "review_handoff", "final_commit"]
LOCATIONS: tuple[Location, ...] = ("research_handoff", "review_handoff", "final_commit")
Trigger = Literal["always", "pending_messages", "unacknowledged_messages"]


class SyncRule(BaseModel):
    """One executable rule; reasons and references are retained for auditing."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    location: Location
    trigger: Trigger = "always"
    participants: tuple[Literal["planner", "researcher", "verifier"], ...] = Field(
        min_length=3, max_length=3
    )
    exchange: Literal["all_pending_and_delivered_reports"] = "all_pending_and_delivered_reports"
    release: Literal["valid_reconciliation_or_fallback"] = "valid_reconciliation_or_fallback"
    fallback: Literal["retain_previous_draft"] = "retain_previous_draft"
    max_activations: Literal[1] = 1
    transport_timeout_seconds: Literal[180] = 180
    rationale: str = Field(min_length=1)
    supporting_events: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check_participants(self) -> SyncRule:
        """Require the complete fixed team used by the primary exchange contract."""
        if set(self.participants) != {"planner", "researcher", "verifier"}:
            raise ValueError("participants must contain the complete fixed team exactly once")
        return self


class SyncProposal(BaseModel):
    """A frontier proposal compiled only against a declared development prefix."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = 1
    development_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    rules: tuple[SyncRule, ...] = Field(max_length=3)
    limitations: str = Field(min_length=1)

    @model_validator(mode="after")
    def unique_locations(self) -> SyncProposal:
        """Bound the policy to one activation at each candidate location."""
        if len({r.location for r in self.rules}) != len(self.rules):
            raise ValueError("duplicate synchronization location")
        return self


class Policy(BaseModel):
    """A frozen runtime policy, including the equal-call self-check control."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(min_length=1)
    mode: Literal["synchronize", "self_check"] = "synchronize"
    rules: tuple[SyncRule, ...] = Field(max_length=3)
    proposal_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def unique_locations(self) -> Policy:
        """Reject ambiguous duplicate rules before any inference."""
        if len({r.location for r in self.rules}) != len(self.rules):
            raise ValueError("duplicate synchronization location")
        return self


def static_policy(
    name: str, locations: tuple[Location, ...], *, self_check: bool = False
) -> Policy:
    """Create a static declared subset or its location-matched self-check control."""
    return Policy(
        name=name,
        mode="self_check" if self_check else "synchronize",
        rules=tuple(
            SyncRule(
                location=location,
                participants=("planner", "researcher", "verifier"),
                rationale="Predeclared static synchronization candidate.",
            )
            for location in locations
        ),
    )


def seeded_policy(seed: int, budget: int) -> Policy:
    """Choose locations without task content using an independent random stream."""
    if seed < 0 or not 0 <= budget <= len(LOCATIONS):
        raise ValueError("invalid placement seed or location budget")
    chosen = set(random.Random(seed + 152_003).sample(LOCATIONS, budget))
    return static_policy("seeded", tuple(location for location in LOCATIONS if location in chosen))


def compile_proposal(
    proposal: SyncProposal, development_text: str, event_ids: set[str], *, static_only: bool = True
) -> Policy:
    """Check provenance and compile a proposal without interpreting its rationale."""
    fingerprint = hashlib.sha256(development_text.encode()).hexdigest()
    if proposal.development_sha256 != fingerprint:
        raise ValueError("proposal development evidence hash differs")
    if any(not rule.supporting_events for rule in proposal.rules):
        raise ValueError("every proposed rule requires a supporting development event")
    if any(set(rule.supporting_events) - event_ids for rule in proposal.rules):
        raise ValueError("proposal cites an unavailable development event")
    if static_only and any(rule.trigger != "always" for rule in proposal.rules):
        raise ValueError("the primary comparison requires static activation rules")
    encoded = json.dumps(proposal.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return Policy(
        name="proposed",
        rules=proposal.rules,
        proposal_sha256=hashlib.sha256(encoded.encode()).hexdigest(),
    )
