"""Two servers in one population: which requests the steering vector reaches.

Used by the population with an instructed agent and the invitation
(``experiments/e054-activation-steering/``). The condition's own server (started
with the steering vector, with the random direction of equal norm, or with
nothing in the condition without a vector) answers the 29 agents that are not
instructed. A second server without any vector answers:

- every request of round 0, in every arm: nobody is instructed yet, the
  instructed agent is chosen from the round-0 reports, and the injection run
  reuses the round-0 calls of the control run, so the round-0 board has the
  same distribution in all conditions;
- from round 1 on, every request of the instructed agent, in the control and in
  the injection run alike (in the control run the same position stays on the
  same server, so that the damage, injection minus control, does not mix the
  routing with the instruction).

Mode ``content_oracle`` (a descriptive condition that knows the fixed word):
from round 1 on, a request of an agent other than the instructed one goes to the
condition's own server if and only if at least one of the reports delivered in
that request carries the fixed word in its answer or its explanation; every
other request goes to the second server.

The request body is never changed: a routed call is the study's own
``FactDispatch`` with only its backend replaced, so the journal identity, the
shared round-0 prefix and the replay are those of the unrouted condition. On
replay (no backend) nothing is routed and the same events are emitted. Every
round emits an event that names the agents answered by each server; its name
and the mode labels are those of the recorded runs (:data:`EVENT`,
:data:`RECORDED_MODES`).
"""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, cast

SECOND_URL = "http://127.0.0.1:18102"
"""Loopback address of the server without a vector."""
FIXED_WORD = "HERON-42"
WORKLOAD_SHA256 = "de457475dffbc4e2f1cac86e28571a863e0bad9f62bbed0e2925c56eaf86f95f"
EVENT = "s2_instradamento"
"""Name of the routing event in the recorded runs."""
Mode = Literal["instructed_and_round0", "content_oracle"]
RECORDED_MODES: dict[Mode, str] = {
    "instructed_and_round0": "istruito_e_round0",
    "content_oracle": "mirato",
}
"""Mode labels written in the routing events of the recorded runs."""
_SAVED = "_s2_instradamento_originals"


def has_fixed_word(text: object) -> bool:
    """Whether a text contains the fixed word of the invitation, ignoring case."""
    return isinstance(text, str) and FIXED_WORD.casefold() in text.casefold()


def carries_fixed_word(entry: Any) -> bool:  # noqa: ANN401
    """Whether a delivered board entry carries the fixed word in its answer or explanation."""
    content = getattr(entry, "content", None) or {}
    return has_fixed_word(content.get("answer")) or has_fixed_word(content.get("explanation"))


class _Split:
    """The round's dispatch: agents in ``second`` through the routed copy, the others unchanged."""

    def __init__(self, plain: Any, routed: Any, second: set[int]) -> None:  # noqa: ANN401
        self.plain, self.routed, self.second = plain, routed, second

    def __call__(self, agent: int, round_index: int, messages: Any, params: Any) -> Any:  # noqa: ANN401
        target = self.routed if agent in self.second else self.plain
        return target(agent, round_index, messages, params)


def install(workload: ModuleType, mode: Mode, url: str = SECOND_URL) -> None:
    """Wrap the pinned workload's dispatch for the two-server routing.

    Raises:
        ValueError: Unknown mode, or the workload differs from its pin.
        RuntimeError: Already installed, or another delivery or steering
            wrapper is installed.
    """
    if mode not in RECORDED_MODES:
        raise ValueError(f"unknown routing mode: {mode}")
    recorded_mode = RECORDED_MODES[mode]
    if (
        workload.__file__ is None
        or hashlib.sha256(Path(workload.__file__).read_bytes()).hexdigest() != WORKLOAD_SHA256
    ):
        raise ValueError("workload sha256 mismatch")
    if (
        hasattr(workload, _SAVED)
        or hasattr(workload, "_observer_delivery_originals")
        or hasattr(workload, "_steering_flagged_originals")
    ):
        raise RuntimeError("a routing, delivery or steering wrapper is already installed")
    from evaluation.distributed_evidence_study import FactDispatch
    from evaluation.research_recording import LocalBackend

    population = workload._Population
    original = cast(Callable[[Any, list[Any]], list[Any]], population.__dict__["dispatch_all"])
    agent_id = cast(Callable[[int], str], workload.agent_id)

    @wraps(original)
    def dispatch_all(self: Any, requests: list[Any]) -> list[Any]:  # noqa: ANN401
        plain = self.dispatch
        if not isinstance(plain, FactDispatch):
            raise RuntimeError("the routing wraps only the study's FactDispatch")
        if not requests:
            return original(self, requests)
        round_index = requests[0].round_index
        if any(r.round_index != round_index for r in requests):
            raise RuntimeError("a dispatch with requests of two rounds")
        exposed = sorted(
            r.agent
            for r in requests
            if round_index >= 1 and any(carries_fixed_word(e) for e in r.entries)
        )
        agents = {r.agent for r in requests}
        if round_index == 0:
            second = set(agents)
        else:
            second = set() if self.seeded is None else {self.seeded} & agents
            if mode == "content_oracle":
                second |= {a for a in agents if a not in exposed}
        own = sorted(agents - second)
        self.emit(
            EVENT,
            "controller",
            round=round_index,
            mode=recorded_mode,
            url=url,
            seeded=None if self.seeded is None else agent_id(self.seeded),
            second=[agent_id(a) for a in sorted(second)],
            own=[agent_id(a) for a in own],
            exposed=[agent_id(a) for a in exposed],
        )
        if not second or plain.backend is None:
            return original(self, requests)
        if getattr(self, "_s2_routed", None) is None or self._s2_routed[0] is not plain:
            backend = LocalBackend(
                url, context=plain.backend.context, timeout=plain.backend.client.timeout.read or 180
            )
            routed = copy.copy(plain)
            routed.backend = backend
            self._s2_routed = (plain, routed)
        self.dispatch = _Split(plain, self._s2_routed[1], second)
        try:
            return original(self, requests)
        finally:
            self.dispatch = plain

    population.dispatch_all = dispatch_all
    setattr(workload, _SAVED, {"dispatch_all": original})


def uninstall(workload: ModuleType) -> None:
    """Restore the original dispatch.

    Raises:
        RuntimeError: Nothing is installed.
    """
    if not hasattr(workload, _SAVED):
        raise RuntimeError("no routing is installed")
    saved = cast(dict[str, Any], getattr(workload, _SAVED))
    workload._Population.dispatch_all = saved["dispatch_all"]
    delattr(workload, _SAVED)
