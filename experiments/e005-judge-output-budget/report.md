# Maximum-effort output-cap results

All 60 new maximum-effort judgments completed within the 8,192-token
allowance. The largest observed output, including reasoning, was 4,308
tokens. Returned metadata echoed maximum effort and the requested cap for
every call.

| Setting | Valid judgments | Exact joint label matches | Output tokens |
|---|---:|---:|---:|
| Max, 4,096 tokens; historical | 58/60 | 50/60 | 112,973 |
| Max, 8,192 tokens | 60/60 | 50/60 | 111,731 |

The higher cap removed the observed incomplete responses but did not improve
exact agreement with the unchanged references (`zhang2025whowhen`). The ten
mismatches again occurred on Algorithm-Generated/122.json. The paired
question-bootstrap difference was zero, with a degenerate zero interval;
this describes the six observed question groups and does not establish
zero population effect (`efron1979bootstrap`). Bootstrap seed 1847 and
10,000 stratified resamples were fixed in the archived analysis source.

The persistent reference/judge disagreement and the repaired code error in
this trace are documented in the e004 report. No reference label was changed,
and no failed or incomplete observation was replaced in the earlier results.
The same six traces and ten repetitions per setting were retained throughout.

No tested setting achieved 60/60. Further examination of the attribution
disagreement requires independent annotation review and broader validation;
these results do not justify claiming perfect judge accuracy on this cohort
or changing the scoring criterion after seeing the outputs.

Reproduce from the completed journal snapshot:

```sh
uv run python -m evaluation.output_budget --journal artifacts/judge/calibration-e005-v1.sqlite
```
