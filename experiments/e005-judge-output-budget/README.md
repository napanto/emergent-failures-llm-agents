# e005: maximum-effort output-cap sensitivity

Two maximum-effort requests in e004 reached the 4,096-token output cap
without a usable judgment. This exploratory follow-up increases that cap
to 8,192 tokens, retaining maximum reasoning effort, the six original traces,
ten repetitions per trace, rubric, schemas and exact scoring. It records
60 new requests and compares them with the exact 60 saved max/4,096 results.
All original observations remain unchanged. Selection includes all six
cases, not only capped or disagreeing examples (`zhang2025whowhen`).

Only `max_output_tokens` changes. Each new request has a distinct experiment
identity. Requests run concurrently as the 1.6-million-token-per-minute
admission allowance permits, with starts spaced by at least 0.1 seconds.
Historical responses are replayed from a fixed snapshot. The complete
protocol, request hashes and source are archived before recording.
Incomplete responses remain unsuccessful in the primary denominator; no
completed answer is selected from repeated retries.

Report valid judgments and exact agent/step/joint agreement out of 60 for each
cap, per-task results and token use. The paired joint-agreement interval
resamples the six question groups within source strata, carrying both caps and
all repetitions together (`efron1979bootstrap`). The study was motivated by
observed cap exhaustion and uses previously examined cases. It cannot
establish held-out judge accuracy or certify that a human attribution label is
causally unique.

Run from the compendium root:

```sh
uv run python -m evaluation.output_budget --prepare-only
uv run python -m evaluation.output_budget --record --cap-tokens <tokens>
uv run python -m evaluation.output_budget
```

Live calls require `OPENAI_API_KEY` in the environment and the shared
journal's token cap, given with `--cap-tokens`; the dispatcher reserves each
request's byte-based worst case against it. The last command replays the
saved responses. An equivalent entry point is
`python -m experiments.e005-judge-output-budget.run`.
