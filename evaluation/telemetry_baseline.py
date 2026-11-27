"""Pinned native AgentTelemetry rules over an explicit, label-free input mapping."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import urllib.request
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol, cast

from emersight.collect import read_jsonl
from emersight.model import Attr, SpanKind, SpanRecord

from evaluation.observations import structural_observations

REVISION = "246838d474114b41e5d3d68bb327e5c462a65d92"
REPOSITORY = "https://github.com/Krishnachaitanyakc/AgentTelemetry"
ROOT = Path("artifacts/baselines/agenttelemetry")
FILES = {
    "src/agenttelemetry/core/spans.py": (
        "b5c5955c80c9204856eba9b8031b591fbff53d0044d5fb0dfb323d7626369e90"
    ),
    "src/agenttelemetry/analysis/anomaly_detection.py": (
        "e8922500f82bf93a2e8b38b29dd42aa5ed1680919ec637094da3b7085aaf1ce8"
    ),
    "LICENSE": "87e71eab2d4ec25ebe384daf6436a9c8afb54a26bc7f22bcc0642075d64bda10",
}
KINDS = {
    SpanKind.AGENT_TURN: "AGENT",
    SpanKind.MODEL_COMPLETE: "LLM_CALL",
    SpanKind.TOOL_EXECUTE: "TOOL_CALL",
    SpanKind.AGENT_DELEGATE: "DELEGATION",
    SpanKind.MEMORY_READ: "MEMORY",
    SpanKind.MEMORY_WRITE: "MEMORY",
}


class NativeDetector(Protocol):
    """The inspected upstream detector's data-only interface."""

    def detect(self, spans: list[dict[str, Any]]) -> list[Any]:
        """Return native anomaly objects without external inference."""
        ...


def acquire(root: Path = ROOT) -> None:
    """Fetch or verify exact upstream sources and retain their original license."""
    for name, expected in FILES.items():
        path = root / name
        if path.exists():
            data = path.read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/Krishnachaitanyakc/AgentTelemetry/{REVISION}/{name}"
            request = urllib.request.Request(url, headers={"User-Agent": "research-compendium/0.1"})
            with urllib.request.urlopen(request, timeout=30) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"pinned baseline source mismatch: {name}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)


def load_detector(root: Path = ROOT) -> NativeDetector:
    """Load only the reviewed, hash-verified modules without package initialization.

    The upstream files remain unmodified. Temporary namespace bindings avoid
    importing unrelated optional adapters; previous module bindings are restored.
    Loading is performed before parallel analyses, not from concurrent threads.
    """
    for name, expected in FILES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"pinned baseline source mismatch: {name}")
    names = (
        "agenttelemetry",
        "agenttelemetry.core",
        "agenttelemetry.analysis",
        "agenttelemetry.core.spans",
        "agenttelemetry.analysis.anomaly_detection",
    )
    previous = {name: sys.modules.get(name) for name in names}
    try:
        for name in names[:3]:
            package = ModuleType(name)
            package.__path__ = [str(root / "src" / name.replace(".", "/"))]
            sys.modules[name] = package
        module: ModuleType | None = None
        for name in names[3:]:
            path = root / "src" / (name.replace(".", "/") + ".py")
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                raise ValueError("cannot load the pinned baseline module")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        assert module is not None
        factory = module.AnomalyDetector
        return cast(
            "NativeDetector", factory(max_retries=5, cost_threshold=1.0, token_growth_factor=2.0)
        )
    finally:
        for name, prior in previous.items():
            if prior is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prior


def map_observations(records: Iterable[SpanRecord]) -> tuple[list[dict[str, Any]], dict[str, bool]]:
    """Translate observed fields, preserving argument equality and event order only."""
    mapped = []
    eligibility = {
        "circular_delegation": True,
        "infinite_retry": True,
        "context_overflow": True,
        "cost_explosion": False,
    }
    for record in structural_observations(records):
        if record.kind not in KINDS:
            continue
        attributes: dict[str, Any] = {"agent.name": record.agent_id}
        original = record.attributes
        if record.kind == SpanKind.AGENT_DELEGATE:
            source, target = record.agent_id, original.get(Attr.MESSAGE_TO)
            attributes.update(
                {"delegation.source_agent": source, "delegation.target_agent": target}
            )
            eligibility["circular_delegation"] &= isinstance(source, str) and isinstance(
                target, str
            )
        elif record.kind == SpanKind.TOOL_EXECUTE:
            name, signature = original.get(Attr.TOOL_NAME), original.get(Attr.DIGEST_IN)
            if isinstance(name, str):
                attributes["tool.name"] = name
            if isinstance(signature, str):
                attributes["tool.input"] = signature
            eligibility["infinite_retry"] &= isinstance(name, str) and isinstance(signature, str)
        elif record.kind == SpanKind.MODEL_COMPLETE:
            inputs = original.get(Attr.MODEL_PROMPT_TOKENS)
            outputs = original.get(Attr.MODEL_COMPLETION_TOKENS)
            identity = original.get(Attr.MODEL_ID)
            attributes.update(
                {"llm.model": identity, "llm.input_tokens": inputs, "llm.output_tokens": outputs}
            )
            eligibility["context_overflow"] &= type(inputs) is int and inputs >= 0
        mapped.append(
            {
                "trace_id": record.trace_id,
                "span_id": record.span_id,
                "name": record.name,
                "agent_span_kind": KINDS[record.kind],
                "start_time_ns": record.start_ns,
                "attributes": attributes,
            }
        )
    return mapped, eligibility


def evaluate(records: Iterable[SpanRecord], detector: NativeDetector) -> dict[str, Any]:
    """Run native predicates and report missing-input and definition limitations."""
    mapped, eligibility = map_observations(records)
    findings = detector.detect(mapped)
    return {
        "revision": REVISION,
        "input_view": "full_observed_fields_with_boundary_order",
        "thresholds": {"max_retries": 5, "cost_threshold": 1.0, "token_growth_factor": 2.0},
        "eligible": eligibility,
        "findings": [
            {
                "category": f.anomaly_type.value,
                "severity": f.severity,
                "root_span_id": f.root_span_id,
                "details": f.details,
                "eligible": eligibility[f.anomaly_type.value],
            }
            for f in findings
        ],
        "limitations": [
            "Kind capture is assumed complete; absent kinds do not establish instrument coverage.",
            "Input signatures preserve equality; missing signatures invalidate retry evaluation.",
            "Circular delegation is trace-wide, not a contiguous temporal-chain predicate.",
            "Context overflow is the native growth proxy, not a measured context-limit violation.",
            "Local inference has no native per-model table entry; cost_explosion is unassessed.",
            "The native timestamp field receives order ranks, not physical nanoseconds.",
        ],
    }


def main() -> None:
    """Acquire the fixed baseline or analyze a recorded trace without inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.fetch:
        acquire()
    if args.trace is not None:
        if args.output is None:
            parser.error("--output is required with --trace")
        report = evaluate(read_jsonl(args.trace), load_detector())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    elif not args.fetch:
        parser.error("choose --fetch or --trace")


if __name__ == "__main__":
    main()
