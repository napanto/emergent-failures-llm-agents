# Structured attribution-rubric validation results

The structured rubric passes the controlled distinction tests but does not
improve exact primary-cause agreement on real traces. Its stringent
counterfactual criterion produces extensive abstention. It is useful for
separating error observations from causal hypotheses, but the present evidence
does not validate it as a replacement for a single-label semantic judge.

The frozen protocol is in [README.md](README.md); the separately specified
development diagnostic is in [development.md](development.md). All 180 study
requests completed, with valid parsed outputs and no output-cap failures.
Both methods used Astra at medium effort and a 4096-token cap. No rubric was
tuned after the held-out outputs were inspected.

## Held-out reference agreement

Thirty distinct question groups received one judgment per rubric: 60 requests,
not 60 distinct traces. The source labels remain unchanged. Exact agreement
means that both the primary agent and zero-based step match the original
Who&When annotation (`zhang2025whowhen`).

| Metric | Baseline rubric | Structured rubric |
|---|---:|---:|
| Valid parsed outputs | 30/30 | 30/30 |
| Single-cause coverage | 30/30 | 11/30 |
| Agent matches | 19/30 | 8/30 |
| Step matches | 14/30 | 8/30 |
| Exact primary agent/step matches | 14/30 | 8/30 |
| Joint-agreement 95% bootstrap interval | 30.0%-63.3% | 13.3%-43.3% |
| Agreement among covered cases | 14/30 (46.7%) | 8/11 (72.7%) |

The paired difference is **-20.0 percentage points**, with a 95% stratified
question-bootstrap interval of **-33.3 to -6.7 points**. The baseline matches
14 labels; the structured rubric retains eight and abstains on the other six.
There are no new matches. Source-stratum results are 10/15 versus 6/15 for
Algorithm-Generated traces and 4/15 versus 2/15 for Hand-Crafted traces.
The bootstrap resamples question groups, preserving the pairing and strata
(`efron1979bootstrap`).

The structured status counts are 11 supported single causes, one joint-cause
assessment and 18 insufficient-evidence assessments. The selective 72.7%
agreement is conditional on only 36.7% coverage and must not be interpreted as
an unconditional accuracy improvement. Independent annotation is needed to
determine whether the abstentions are appropriate or excessively conservative.

The first observed error matches the reference in 15/30 cases; the reference
appears somewhere in the error inventory in 19/30. Neither number is a
decisive-cause accuracy score. Broader error inventory and single-cause
attribution are different annotation targets (`in2026multiperspective`).

## Executable causal contracts

Each family has ten variants generated with seeds 0-9. References come from
executing the specified state transitions and enumerating admissible
corrections, independently of model outputs.

| Family | Cause/status contract | Other applicable checks |
|---|---:|---:|
| Fully repaired error followed by an independent error | 10/10 | 10/10 |
| Repaired shared value with a surviving stale copy | 10/10 | 10/10 |
| Two errors requiring joint correction | 10/10 | 10/10 |
| Initial error propagated downstream | 10/10 | 10/10 |
| Successful task after recovery | 10/10 | 10/10 |
| Observationally identical traces with different hidden causes | 10/10 | 10/10 |

All 60 variants pass every applicable check. In the five fully observed
families, all 50 variants also have the expected first-error location,
known-error locations, recovery labels and no extra unsupported error
locations. In the hidden-input family, first-error, inventory and recovery
checks are **unassessed**, not perfect scores; cause/status and internal
coherence are the applicable checks.

Each 10/10 cause rate has a 95% Wilson interval of **72.2%-100%**
(`brown2001interval`). These intervals concern variants within six fixed
workflow templates. The results do not establish a zero error rate on
real-world workflows, unrestricted interventions or new templates. Explanation
quality beyond the mechanically tested constraints has no independent score.

## Original six development traces

Ten fresh structured judgments were obtained for each original trace, giving
the same 60-judgment denominator as the historical Astra medium baseline.
This is a development diagnostic, not held-out validation; the baseline was
recorded earlier rather than concurrently.

| Original trace | Baseline primary matches | Structured primary matches | Structured abstentions |
|---|---:|---:|---:|
| Algorithm-Generated/122.json | 0/10 | 0/10 | 10/10 |
| Algorithm-Generated/80.json | 10/10 | 0/10 | 10/10 |
| Algorithm-Generated/81.json | 10/10 | 0/10 | 10/10 |
| Hand-Crafted/12.json | 10/10 | 10/10 | 0/10 |
| Hand-Crafted/33.json | 10/10 | 0/10 | 10/10 |
| Hand-Crafted/48.json | 10/10 | 0/10 | 10/10 |
| Total | **50/60** | **10/60** | **50/60** |

Causal status and primary location are stable across all ten repetitions of
each case: zero disagreements among the 270 within-case pairs. This stability
does not validate the labels or imply that every explanatory field is identical.
The descriptive paired difference is -66.7 points; the six-question bootstrap
interval is -100.0 to -33.3 points. The small, previously inspected cohort
does not support generalization from that interval.

For the persistent case Algorithm-Generated/122.json, all ten outputs identify
the BingAPI_Expert import error at step 3 as the first observed error and mark
it recovered. They separately identify unsupported coordinates introduced by
Accessibility_Expert at step 7 as not recovered. All ten abstain from a unique
decisive cause: the trace does not establish that correcting the coordinates
alone would produce task success, and candidate coverage remains unresolved.
The original step-3 reference is retained. This result distinguishes the
concepts without proving either that the benchmark label is wrong or that the
model's causal assessment is correct.

## Post-hoc checker correction

The frozen checker flags three held-out outputs and ten development outputs
because multiple inventory entries share an agent/step. That constraint was
overly restrictive: one action can contain distinct errors, with different
recovery states. For example, a parsing exception can be repaired while a
separate search-method error in the same submitted program persists.

The original coherence results remain **27/30** and **50/60** in the frozen
summaries. Separately named post-hoc diagnostics remove only the action-unique
inventory constraint; all other location and evidence checks then pass for
**30/30** and **60/60**. The correction is implemented and regression-tested in
`evaluation/rubric_diagnostics.py`. It changes no primary match, coverage,
prediction, reference label or API request. It verifies structure only, not
the semantic truth of each listed error. Future annotation should identify
individual errors separately from their shared action location.

## Reproduction

Networking-disabled replay reproduces all four primary/development judgment
and summary files byte-for-byte. The full frozen journal snapshot is
`artifacts/judge/calibration-e006-v1.sqlite`; new live calls must continue to
use the shared live journal, never this snapshot. Source and request manifests
and replay hashes are archived under `artifacts/judge/e006-v1/` and
`artifacts/judge/e006-development-v1/`.

The 120-request primary run took 865.37 seconds; the 60-request development
diagnostic took 106.05 seconds after it. Admission respected the rate
allowance. Maximum observed output was 1421 tokens in the primary run and 1209
in the development diagnostic, below the 4096-token cap. The shared journal
then held 543 recorded calls, including an excluded schema smoke.

The rubric's explicit error/recovery distinction is supported by the controlled
tests. Its strict single-cause criterion is unsuitable as the sole benchmark
judge at the observed coverage. Retain original reference scoring, use the
structured output for diagnostic analysis, and obtain independent annotations
of causal support and recovery before assigning it an oracle role. Human
review of the new real-trace fields remains pending.
