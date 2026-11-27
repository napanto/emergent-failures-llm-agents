# Revised research-workflow development pilot

The first pilot exposed low write-intervention reachability and friction in
the answer and termination contract. This revision evaluates a new workload
contract on the same twelve development questions, seeds and unit allocation.
It is a development comparison, not a held-out test or a prompt-component
ablation. The original records and scores remain unchanged.

Workload version 4 changes three related components:

- Answers are requested as minimal phrases, with explanations in a separate
  field. Yes/no answers are requested as exactly yes or no; occupation labels
  use the singular form. No reference answer is supplied, no generated answer
  is shortened by the evaluator, and original HotpotQA scoring remains in use
  (`yang2018hotpotqa`).
- The verifier has an explicit `verify` action with a supported or
  needs-revision assessment. Approval applies only to the currently read
  stored version. Any later write invalidates that approval. Each activation
  sees available actions, current claim version, last assessment and finish
  readiness. Finish returns the exact approved stored claim. An agent's
  assessment is an observation, not independent semantic ground truth.
  Cited documents must have been returned by search, and approval requires
  nonempty citations. These checks establish availability, not that the
  cited sentence semantically supports the claim.
- Value substitution targets the first eligible claim write, regardless of
  its author. The actual writer is recorded independently. This fixed rule
  does not inspect control success or reference labels. A run without a write
  remains unapplied and stays in the denominator. Prompt interventions retain
  the original seeded role/activation rule.

Retrieval, the 18-turn limit, 1024-token action cap, document permutations,
inference configuration and pairing semantics remain as specified for the
original pilot. The causal target is operational application and propagation,
distinct from unique semantic responsibility (`liu2026whowhenpro`). All
post-intervention requests are freshly recorded, even after reconvergence.

Application role binding and the inner ledger use a context independent of
trace annotations. An incorrectly labeled span therefore does not change the
role supplied to the acting agent or the identity in the reference ledger.
This separation is regression-tested by deliberately mislabeling the tracer.

The grid has 48 primary runs: twelve question/seed blocks times four
conditions. Two additional fresh controls check the first question on its
original and alternate recording units. All failed and unapplied runs remain
reported. Metrics and question-stratified bootstrap settings match the first
pilot (`efron1979bootstrap`). A comparison of the bundled revisions cannot
isolate which individual change affects performance.

Structural analyses use a view that removes injection/cache markers and
replaces span timestamps by order-preserving boundary ranks. The ranks carry
ordering, not physical time. The raw original spans remain available for
separate timing studies. All scoring is recomputed on replay and checked
against original recorded rows.

From the compendium root, after recording-unit evidence is supplied:

```sh
uv run python -m evaluation.research_revision --prepare-only
uv run python -m evaluation.research_revision --record
uv run python -m evaluation.research_revision
```

The final command replays without inference. The new request namespace,
journal, source bundle and results are separate under
`artifacts/e001/pilot-v2/` and `results/pilot-v2/`. Main collection is disabled.
Both the protocol and source are frozen before the revised outputs are read.

The original pilot remains reproducible at its recorded source revision.
The current checkout also supports explicit compatible offline replay:

```sh
uv run python -m evaluation.research_pilot --allow-revised-source
```

This records the current replay-source hashes separately and still requires
identical request identities, effects, schedules, graph relationships and
recomputed scores. It cannot authorize fresh recording against an altered
original source manifest.
