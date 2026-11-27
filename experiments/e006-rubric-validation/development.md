# Exploratory comparison on the original six traces

This secondary diagnostic applies the frozen e006 structured rubric to exactly
the six development traces used in e003-e005, ten fresh judgments per trace.
These are 60 new judgments on six familiar traces. The comparison preserves the
original medium-effort Astra baseline's denominator of 60, but is exploratory:
these traces informed rubric development and cannot provide held-out evidence.
The primary e006 validation remains the separate 30-question cohort and the
60 controlled variants. No rubric or scoring change follows inspection of
those held-out outputs.

The question, history, Astra model, medium effort and 4096-token cap match the
old medium-effort comparison. Only the frozen new rubric/schema differs.
Historical e003 responses supply the baseline, so recording time is also a
potential confound. Replicate IDs allocate fresh calls; numeric repetition
indices are not provider sampling seeds. Selection and request identities are
archived before dispatch. The rate admission controls of e006 remain in
force; this diagnostic starts after the primary run settles.

Metrics retain original exact primary agent/step agreement, coverage and
coherence. First-error and inventory matches remain separate secondary counts.
The report includes the distribution of causal status, primary and joint sets
per trace, and pairwise repeat disagreement among valid outputs. Case-mean
differences receive a descriptive 95% stratified question-cluster bootstrap
interval (10,000 resamples, seed 6014; `efron1979bootstrap`). Only six question
clusters contribute to that interval; it is not a generalization guarantee.

Run from the repository root:

```sh
uv run python -m evaluation.rubric_development --prepare-only
uv run python -m evaluation.rubric_development --record --cap-tokens <tokens>
uv run python -m evaluation.rubric_development
```

Live recording takes the shared journal's token cap with `--cap-tokens`.
The final command replays. Source and request manifests are archived under
`artifacts/judge/e006-development-v1/`; generated files are
`results/development-judgments.json` and `results/development-summary.json`.
