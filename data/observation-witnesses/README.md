# Finite observation-information-loss witnesses

These generated fixtures exhibit completed application histories with different
reference answers but identical reduced observations. They establish existence
under an explicit observation contract; they are not a sample from which to
estimate failure rates. Twelve parameter values per family produce 24 pairs
(48 histories). No inference service is used.

## Construction and reference

`evaluation.observation_witnesses` executes actual store or mailbox operations
and records their spans. References come from the separate application-effect
ledger, not from the reconstructed graph or a detector's output.

| Family | Histories in each pair | Reference | Removed signal |
| --- | --- | --- | --- |
| `stale_value` | A reader observes a value; another actor rewrites either the same value or a different value; the reader writes its result. | Whether a cross-actor value change occurs between the read and the reader's accepted write. | Value digests |
| `message_origin` | Two producers enqueue equal-content messages; a consumer dequeues the first or the second. | The sender of the actually consumed message. | Explicit causal-parent link |

The stale-value reference compares actual ledger values, actor identities,
keys and operation indices. It denotes a structural stale-generation witness,
not demonstrated task harm. Both message histories are valid; their distinction
is provenance identity, not success versus failure. The producer spans and
message IDs are retained even when the consumer's causal-parent link is removed.

## Exact observation contract

The observer receives the projected span list only. It does not receive the
application ledger, construction variant, changed value or queue-selection
input. `structural_observations` replaces times with distinct boundary ranks,
preserving order and equality, and excludes injection and cache markers.
`without` applies the declared signal removal. `observe` then consistently
renames incidental trace/span IDs and their parent references. All remaining
fields, attributes, span kinds, status values and ranked boundaries participate
in equality. Absolute timestamps and durations are outside this contract.

The generator checks, for every pair:

1. The application references differ.
2. Observations before the declared signal removal differ.
3. The complete reduced observations are equal.

For histories `h1`, `h2`, reference `R` and reduction `O`, the checked property
is `O(h1) = O(h2)` and `R(h1) != R(h2)`. A deterministic classifier receiving
only `O(h)` therefore cannot return the correct distinct reference for both
histories. Abstention remains possible. This is stronger than showing that a
particular implemented detector misses one case after an ablation.

## Scope

The results concern these completed histories and this observer interface.
They do not establish that this particular digest encoding or attribute name
is indispensable: raw values or a delivered-message identifier could carry
equivalent information. Additional application inputs, sensors or constraints
can distinguish the pairs. These fixtures do not measure natural occurrence,
prove that all faults are detectable with the retained signals, or establish
indefinite ambiguity in a continuing system. A sampling confidence interval
would not quantify the existence claim.

Sampath et al.'s diagnosability definition requires a finite detection bound
over every relevant continuation of a live language; one finite ambiguous pair
does not disprove that property (`sampath1995diagnosability`, definition 1).
Bauer et al.'s three-valued semantics quantifies over infinite continuations
of a finite prefix (`bauer2011runtime`, definition 2.4). The fixtures here use
an explicitly completed finite-history reference and do not substitute it for
either paper's semantics.

## Reproduction

From a matching compendium and sibling library checkout:

```sh
uv sync --locked
uv run python -m evaluation.observation_witnesses
uv run pytest tests/test_observation_witnesses.py
```

Each family JSON contains both independent effect ledgers, both full normalized
observations, the two references and their shared reduced observation.
`summary.json` contains counts. Existing generated files are accepted only
when their canonical bytes match; a conflicting regeneration fails.
