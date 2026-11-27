# e004: Astra reasoning-effort sweep

This exploratory follow-up measures agreement with the same human attribution
labels, repeatability, latency and token use as e003. Its six question groups
are unchanged, and the scoring rubric, full histories, structured-output
schemas and 4,096-token output cap are identical. Reference answers and
attribution labels remain hidden from the model (`zhang2025whowhen`).

The historical medium-effort baseline is the exact 60 Astra responses from
e003. Record ten new judgments per case at each of high, xhigh and max
reasoning effort: 180 new requests, 60 per level. Only the reasoning-effort
request parameter changes between levels. Report all four scores out of 60.
The stated target is 60/60 valid, exact agent-and-step matches. Every recorded
outcome is retained. There is one prespecified batch per effort level; a
successful batch is not selected by repeatedly discarding unsuccessful ones.
All three higher levels may be in flight together, so a 60/60 result does not
cancel other requests already dispatched.

Requests are hash-ordered within repetition blocks, each containing all six
cases and all three new levels. A dispatcher admits as many requests as the
token allowance permits, up to all 180. Starts are separated by at least 0.1
seconds. The token allowance is 1.6 million per minute, below the verified
2 million TPM Tier 3 allowance. Rate estimates use the previous measured
input count, an 8,192-token framing allowance and the entire output cap.
Requests awaiting admission are not counted as failed model judgments.

The total output cap includes reasoning and visible output. Incomplete and
malformed responses count as unsuccessful in the primary denominator and
are reported separately. A token-cap sensitivity study, if needed, is a
separately labelled experiment with its own fixed inputs and cap. It must not
silently replace capped responses in this comparison.

Primary outcomes are exact agent, step and joint label agreement. Secondary
outcomes are label variation across repetitions, incomplete responses,
reasoning/total output tokens and client-observed latency. Uncertainty
resamples question groups within the two source strata, carrying all effort
levels and repetitions together (`efron1979bootstrap`).
The six tasks were already examined in e003, and medium was recorded earlier;
this is not a held-out validation or a fully contemporaneous causal comparison.
Reaching 60/60 on this cohort does not establish general judge accuracy.

Run from the compendium root, with `OPENAI_API_KEY` in the environment for
live recording:

```sh
uv run python -m evaluation.effort --prepare-only
uv run python -m evaluation.effort --record --cap-tokens <tokens>
uv run python -m evaluation.effort
```

The last command replays saved responses. The entry point is also available
as `python -m experiments.e004-judge-effort.run`. Generated judgments and
summaries are written to `results/`; raw responses and frozen source snapshots
remain in the ignored artifact archive. New live calls always use the shared
live journal, and historical baseline access is replay-only. In live mode the
dispatcher also keeps the journal's token cap, given with `--cap-tokens`: it
reserves each request's byte-based worst case before dispatch, and requests
that do not fit wait until earlier reservations settle.
