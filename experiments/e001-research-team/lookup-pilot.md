# Exact-title lookup development pilot

The revised pilot contained a retrieval stall in which a query exactly naming
the supplied Styrax document repeatedly returned three species documents.
The overlap scorer tied all four on the same word and broke the tie by seeded
document order. Thus a known document could remain inaccessible through the
stated search interface despite being present in the task corpus.

Iteration 3 retains workload version 4 and changes one retrieval rule: an
exact normalized document-title query returns that document first. Remaining
results retain the original overlap ordering and the total result count stays
at three. Non-title queries are unchanged. The instructions disclose this
lookup behavior. Original sentence coordinates, including blanks, are retained.
The lookup rule uses document titles, never answer or attribution references.

The same twelve development questions, seeds, unit assignment, four conditions,
18-turn limit, verification contract and pinned inference settings are used.
There are 48 primary runs and two separate fresh quality checks. The cohort is
already inspected and cannot support a held-out generalization claim. Results
are retained under a new namespace; no earlier response or score is replaced.
Original HotpotQA scoring and question-grouped uncertainty remain unchanged
(`yang2018hotpotqa`, `efron1979bootstrap`).

```sh
uv run python -m evaluation.research_revision --iteration 3 --prepare-only
uv run python -m evaluation.research_revision --iteration 3 --record
uv run python -m evaluation.research_revision --iteration 3
```

The default command without `--record` replays. Artifacts and results are in
`artifacts/e001/pilot-v3/` and `results/pilot-v3/`. Main collection remains
disabled. Prior iterations retain their recorded source snapshots; explicit
compatible offline replay requires identical requests, effects, graphs and
recomputed scores and cannot authorize new recording with changed sources.
