# Native telemetry-rule comparison

The native AgentTelemetry detector is executed unmodified at revision
`246838d474114b41e5d3d68bb327e5c462a65d92`. Its source files and license are
verified by SHA-256 before import. This comparison concerns the toolkit's
four native predicates, separately from its paper's broader fault catalogue
and the later benchmark ceiling scorer (`balusu2026agenttelemetry`).

| Native rule | Observed inputs | Interpretation |
|---|---|---|
| Circular delegation | Source and destination of delegation spans | A cycle anywhere in the trace-wide graph |
| Infinite retry | Tool name and argument signature | At least five identical calls anywhere in a trace |
| Context overflow | Ordered input-token counts | Two consecutive increases by at least a factor of two |
| Cost explosion | An explicit per-span value or the native per-model table | Unassessed for the local inference configuration |

The native circular rule does not require a contiguous delegation chain;
its result must not be equated with the emersight temporal-chain predicate.
Repeated calls and token growth are finite observable patterns, not proof of
an infinite loop, a context-limit violation or task harm. Default thresholds
are retained rather than tuned on pilot outcomes.

`evaluation.telemetry_baseline` maps the recorded span kind to the native
root-level `agent_span_kind` field. It supplies only observed agent identities,
delegation destinations, tool names, input signatures, token counts and
ordering. Argument digests preserve equality without exposing argument text.
Missing signatures invalidate retry evaluation; they are not evidence that
unknown arguments are identical. Missing token counts or delegation identities
are also reported as missing information. The comparison assumes complete
capture of the relevant span kinds; absence after deleting a signal is not
evidence of absent behavior.

Injection labels, condition names, cache flags, reference-ledger fields and
experimental file paths are excluded from the predictor input. Timestamp
fields receive order-preserving boundary ranks. The native implementation
uses these fields only for sorting; the ranks are not physical nanoseconds
and cannot support latency claims. The local backend has no entry in the
native per-model table, so the cost_explosion check is unassessed and its zero
fallback is not a measurement.

Sources remain outside versioned code under `artifacts/baselines/agenttelemetry/`.
The original Apache-2.0 license is retained with them. Acquire or verify the
sources, then analyze a stored span stream:

```sh
uv run python -m evaluation.telemetry_baseline --fetch
uv run python -m evaluation.telemetry_baseline --trace path/to/spans.jsonl --output path/to/findings.json
```

This command does not perform inference. It preserves native findings and
reports their input eligibility separately. Pilot applications are development
analyses; confirmatory comparisons require the full main-study protocol and
its independently specified behavioral references.
