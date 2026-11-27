# Reasoning-effort results

The sweep completed its 180 new API requests. The table uses the unchanged
six question groups and ten repetitions per setting. Medium is the exact
historical Astra baseline from e003; high, xhigh and max were newly recorded.
All settings use the same 4,096-token total output cap and exact reference
agent/step matching (`zhang2025whowhen`).

| Effort | Valid judgments | Exact joint label matches | Reasoning tokens |
|---|---:|---:|---:|
| Medium, historical | 60/60 | 50/60 | 5,355 |
| High | 60/60 | 49/60 | 32,810 |
| Xhigh | 60/60 | 50/60 | 58,698 |
| Max | 58/60 | 50/60 | 107,892 |

No setting reached 60/60. Increasing effort increased reasoning-token use
without improving aggregate exact agreement on this cohort. High regressed
on one repetition of Algorithm-Generated/80.json. Two max responses on
Algorithm-Generated/122.json exhausted the output cap without a usable
judgment. Those responses remain unsuccessful in the denominator.

All completed judgments on Algorithm-Generated/122.json at every tested
effort level selected Accessibility_Expert at step 7. The supplied reference
labels BingAPI_Expert at step 3, with the explanation that its code is
incorrect. The trace records a NameError at step 4, the missing import being
added at step 5, and successful execution at step 6. At step 7, another agent
uses coordinates without a documented lookup and bases the final distance
ranking on them. Thus the judge/reference disagreement concerns a repaired
earlier code error versus a later grounding failure. This does not establish
that the reference label is wrong or uniquely correct. It warrants an
independent annotation audit; no label or recorded score is changed here.

Per-task results, all outcomes and stratified question-bootstrap intervals
are in `results/judgments.json` and `results/summary.json`
(`efron1979bootstrap`). There are six independent questions, and this is an
exploratory follow-up on previously examined data. The historical baseline
and variable admission times also limit causal interpretation.

The completed journal snapshot is retained separately from the live journal.
Reproduce the analysis with:

```sh
uv run python -m evaluation.effort --journal artifacts/judge/calibration-e004-v1.sqlite
```

The maximum-effort output-cap sensitivity is reported separately as e005.
