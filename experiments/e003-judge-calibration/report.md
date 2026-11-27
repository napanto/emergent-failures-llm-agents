# Initial judgment-repeatability diagnostic

The initial diagnostic completed all 120 requests: six distinct Who&When
question groups, two models, and ten fresh judgments per model and group.
Every response completed and supplied a valid structured judgment. Scoring
used the preserved human reference labels and exact agent/step matching
(`zhang2025whowhen`), with results in `results/judgments.json` and
`results/summary.json`.

| Measurement | GPT-5.6 Sol | GPT-6 Astra |
|---|---:|---:|
| Exact agent-and-step label matches | 48/60 (80.0%) | 50/60 (83.3%) |
| Tasks with a correct majority judgment | 5/6 | 5/6 |
| Tasks with identical agent/step labels across all ten judgments | 4/6 | 6/6 |
| Disagreeing pairs of repeats | 25/270 | 0/270 |
| Mean client-observed request latency | 283.6 s | 276.9 s |
| Total output tokens, including reasoning | 23,426 | 10,533 |

The paired difference in exact agreement was 3.3 percentage points. The
stratified question bootstrap interval was 0.0 to 10.0 points. The two models
had the same majority accuracy; the difference arose from two Sol judgments
on one question. Both models disagreed with the reference label on
Algorithm-Generated/122.json in every repetition. That negative result
remains in the reported denominator.

Astra exhibited no agent/step label changes across the observed repetitions.
Sol varied on Algorithm-Generated/122.json and Hand-Crafted/12.json. This
is a descriptive repeatability result for six inputs. It does not establish
deterministic generation or population-wide superiority. The 270 repeat
pairs are dependent; they are not 270 independent validation examples.
Intervals resample the six question groups, retaining model pairing and all
repetitions (`efron1979bootstrap`). The small task count limits inference.

Client concurrency increased from four to sixteen and then to all remaining
requests during acquisition. Input messages, schemas, reasoning settings and
replicate identities stayed fixed. Execution-change timestamps are retained
with the request manifest. Consequently this study does not isolate a causal
effect of client concurrency on judgment variation.
Live headers confirmed 5,000 requests/minute and 2,000,000 tokens/minute for
each model. No requests failed or were repeated through automatic retries.

Each model received 681,840 input tokens, of which 613,494 were reported as
cached and 68,166 as cache writes. Approximately 90% of input tokens were
cached because each diagnostic input was repeated ten times; a grid of
distinct long traces would not share this proportion. The journal also holds
two transport smoke tests, which are outside the diagnostic counts.

After all workers completed, results were regenerated from the complete
journal. Repeating the analysis with socket connections disabled produced
identical hashes for the judgment and statistical-summary files, and did
not change the recording journal. Replay reproduces saved observations; it
does not constitute a fresh model repetition. The token-usage report is
reproducible with:

```sh
uv run python -m evaluation.pilot --journal artifacts/judge/calibration-e003-initial-v1.sqlite
uv run python -m evaluation.usage --journal artifacts/judge/calibration-e003-initial-v1.sqlite
```

Broader calibration and held-out evaluation are still required before
treating either judge as validated for the research workloads. The six
diagnostic question groups remain excluded from that held-out evaluation.
