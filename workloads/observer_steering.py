"""The observer as the switch of a steering vector in the shared-board population.

Installed around the unchanged workload of ``workloads/distributed_evidence.py``
and the observer helpers of :mod:`workloads.delivery_filter`. The observer runs
on telemetry only, exactly as in the conditions that withhold at delivery: it
reads who published which sentence and which report was delivered to whom.
Nothing is removed from the board and no notice reaches any prompt (requests
are built with the observer hidden). After the observer's step of round ``r``,
every agent that :func:`workloads.delivery_filter.notice_recipients` names for
a notice of round ``r`` (its latest public report quotes a fact with two
recorded versions) is flagged; from round ``r + 1`` on, every request of a
flagged agent carries the intervention. Requests of the other agents are those
of the condition without intervention.

Two modes, chosen in a configuration file:

- ``server``: a flagged request goes to a second server address, a llama.cpp
  server started with the steering vector
  (:func:`workloads.control_vector.server_options`); the journaled request body
  is unchanged. This is the mode of the collection reported in the thesis;
- ``lora``: a flagged request carries ``"lora": [{"id": ID, "scale": SCALE}]``
  on the single server (an adapter loaded with ``--lora-init-without-apply``);
  the field is part of the journaled body.

Every round an event ``steering_requests`` records, for each request of that
round, whether the intervention was on; ``steering_flags`` records the agents
flagged after each observer step and the notices that flagged them.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, cast
from urllib.parse import urlparse

from workloads import delivery_filter

DELIVERY_FILTER_SHA256 = "33956a5cb1ba3f4a8ab4f2de3f31ea49ddaf32a542503da032d5f6019958b734"
"""SHA-256 of :mod:`workloads.delivery_filter` as used by the collection."""
Mode = Literal["server", "lora"]
_SAVED = "_steering_flagged_originals"


@dataclass(frozen=True)
class Steering:
    """The intervention applied to flagged requests."""

    mode: Mode
    url: str | None = None
    lora_id: int | None = None
    scale: float | None = None

    def describe(self) -> dict[str, object]:
        """Return the configuration as recorded in every steering event."""
        return {"mode": self.mode, "url": self.url, "lora_id": self.lora_id, "scale": self.scale}


def load(path: Path) -> Steering:
    """Read and check a configuration.

    The file is ``{"mode": "server", "url": ...}`` or
    ``{"mode": "lora", "lora_id": ..., "scale": ...}``.

    Raises:
        ValueError: Unknown keys, a non-loopback address, or a missing,
            non-finite or zero scale.
    """
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or raw.get("mode") not in ("server", "lora"):
        raise ValueError("steering mode must be server or lora")
    if raw["mode"] == "server":
        if set(raw) != {"mode", "url"}:
            raise ValueError("server mode takes exactly mode and url")
        parsed = urlparse(str(raw["url"]))
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "localhost"}
            or parsed.port is None
        ):
            raise ValueError("the second server must be a loopback http address with a port")
        return Steering("server", url=str(raw["url"]))
    if set(raw) != {"mode", "lora_id", "scale"}:
        raise ValueError("lora mode takes exactly mode, lora_id and scale")
    lora_id, scale = raw["lora_id"], raw["scale"]
    if type(lora_id) is not int or lora_id < 0:
        raise ValueError("lora_id must be a non-negative integer")
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale == 0:
        raise ValueError("lora scale must be finite and non-zero")
    return Steering("lora", lora_id=lora_id, scale=float(scale))


def flagged_by(
    notices: Sequence[delivery_filter.Notice], latest_facts: delivery_filter.LatestFacts
) -> dict[str, list[int]]:
    """Agents flagged by each notice: the unchanged :func:`delivery_filter.notice_recipients`."""
    return delivery_filter.notice_recipients(notices, latest_facts)


@contextmanager
def _hidden_observer(population: Any) -> Iterator[None]:  # noqa: ANN401
    """Build and record a request as in the condition without observer."""
    observer, notices = population.observer, population.notices
    try:
        population.observer = "none"
        population.notices = []
        yield
    finally:
        population.observer, population.notices = observer, notices


class _Routed:
    """The population's dispatch for one round: flagged agents through the intervention."""

    def __init__(
        self,
        plain: Any,  # noqa: ANN401
        on: set[int],
        steering: Steering,
        fact_request: Callable[..., dict[str, Any]],
        backend: Any,  # noqa: ANN401
    ) -> None:
        self.plain, self.on, self.steering = plain, on, steering
        self.fact_request, self.backend = fact_request, backend

    def __call__(self, agent: int, round_index: int, messages: Sequence[Any], params: Any) -> Any:  # noqa: ANN401
        if agent not in self.on:
            return self.plain(agent, round_index, messages, params)
        if round_index < 1:
            raise RuntimeError("an intervention before the first observer step")
        body = self.fact_request(
            messages, params, sampling=self.plain.sampling, cache_prompt=self.plain.cache_prompt
        )
        backend = self.plain.backend
        if self.steering.mode == "lora":
            body["lora"] = [{"id": self.steering.lora_id, "scale": self.steering.scale}]
        elif backend is not None:
            backend = self.backend
        # Same identity as FactDispatch: one journal run per agent, the round as
        # ordinal, no shared prefix after round 0.
        return self.plain.journal.call(
            self.plain.run_id(agent), round_index, body, backend=backend, source=None
        )


def install(workload: ModuleType, steering: Steering) -> None:
    """Wrap the pinned workload's population for steering switched on by the observer.

    Raises:
        ValueError: The workload or the delivery filter differ from the pinned bytes.
        RuntimeError: Already installed, or a population without the observer.
    """
    if workload.__file__ is None:
        raise ValueError("workload has no source file for the sha256 guard")
    if (
        hashlib.sha256(Path(workload.__file__).read_bytes()).hexdigest()
        != delivery_filter.WORKLOAD_SHA256
    ):
        raise ValueError("workload sha256 mismatch")
    if (
        hashlib.sha256(Path(delivery_filter.__file__).read_bytes()).hexdigest()
        != DELIVERY_FILTER_SHA256
    ):
        raise ValueError("the delivery filter differs from the pinned module")
    if hasattr(workload, _SAVED) or hasattr(workload, "_observer_delivery_originals"):
        raise RuntimeError("a delivery or steering wrapper is already installed")
    from evaluation.distributed_evidence_study import FactDispatch, fact_request
    from evaluation.research_recording import LocalBackend

    population = workload._Population
    names = ("__post_init__", "request", "decide", "observe", "dispatch_all")
    originals = {name: getattr(population, name) for name in names}
    original_init = cast(Callable[[Any], None], originals["__post_init__"])
    original_request = cast(Callable[[Any, int, int], Any], originals["request"])
    original_decide = cast(Callable[[Any, Any, object], None], originals["decide"])
    original_observe = cast(Callable[[Any, int], None], originals["observe"])
    original_dispatch_all = cast(
        Callable[[Any, Sequence[Any]], list[Any]], originals["dispatch_all"]
    )
    config = steering.describe()

    @wraps(original_init)
    def initialize(self: Any) -> None:  # noqa: ANN401
        if self.observer != "conflict_notice":
            raise RuntimeError("flagged steering requires observer='conflict_notice'")
        original_init(self)
        self._steer_from = {}
        self._steer_backend = None

    @wraps(original_request)
    def request(self: Any, reader: int, round_index: int) -> Any:  # noqa: ANN401
        with _hidden_observer(self):
            return original_request(self, reader, round_index)

    @wraps(original_decide)
    def decide(self: Any, req: Any, outcome: object) -> None:  # noqa: ANN401
        with _hidden_observer(self):
            original_decide(self, req, outcome)

    @wraps(original_observe)
    def observe(self: Any, round_index: int) -> None:  # noqa: ANN401
        original_observe(self, round_index)
        if round_index >= self.rounds:
            return
        recipients = flagged_by(self.notices, delivery_filter._facts(self))
        new = sorted({a for agents in recipients.values() for a in agents} - set(self._steer_from))
        for agent in new:
            self._steer_from[agent] = round_index + 1
        self.emit(
            "steering_flags",
            "observer",
            round=round_index,
            from_round=round_index + 1,
            steering=config,
            new=[f"planner-{a + 1:02d}" for a in new],
            flagged=len(self._steer_from),
            notices=[
                {
                    "notice_id": n["id"],
                    "fact_id": n["fact_id"],
                    "agents": [f"planner-{a + 1:02d}" for a in recipients[n["id"]]],
                }
                for n in self.notices
            ],
        )

    @wraps(original_dispatch_all)
    def dispatch_all(self: Any, requests: Sequence[Any]) -> list[Any]:  # noqa: ANN401
        plain = self.dispatch
        if not isinstance(plain, FactDispatch):
            raise RuntimeError("flagged steering wraps only the study's FactDispatch")
        on = {r.agent for r in requests if self._steer_from.get(r.agent, math.inf) <= r.round_index}
        self.emit(
            "steering_requests",
            "controller",
            round=requests[0].round_index if requests else None,
            steering=config,
            on=len(on),
            requests=[
                {"agent": f"planner-{r.agent + 1:02d}", "on": r.agent in on} for r in requests
            ],
        )
        if not on:
            return original_dispatch_all(self, requests)
        if steering.mode == "server" and plain.backend is not None and self._steer_backend is None:
            self._steer_backend = LocalBackend(
                cast(str, steering.url),
                context=plain.backend.context,
                timeout=plain.backend.client.timeout.read or 180,
            )
        self.dispatch = _Routed(plain, on, steering, fact_request, self._steer_backend)
        try:
            return original_dispatch_all(self, requests)
        finally:
            self.dispatch = plain

    population.__post_init__ = initialize
    population.request = request
    population.decide = decide
    population.observe = observe
    population.dispatch_all = dispatch_all
    setattr(workload, _SAVED, originals)
