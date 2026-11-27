# E025 numerical prediction sheet

This document publishes the numerical prediction sheet of E025 and its check
against the recorded grid. With the hypotheses of the protocol (`README.md`),
it is one of the two sheets fixed before the data that Rules 1 and 2 of the
three-role team in `rules/RULES.md` rest on; its rule R3 is the refutation
rule of Rule 2.

## Provenance

The sheet was written on 11 October 2026 at 19:55 Europe/Rome (17:55 UTC),
four minutes before the protocol was fixed and fifteen days before the
collection of 26–27 October 2026. It was kept outside the repository until
1 November 2026, after the main collection and its analysis. Its writing time
rests on the sheet's own date line and on the last modification time of the
file that held it, 11 October 2026 at 19:54:55 Europe/Rome; the SHA-256 of
that file is given in `README.md`. The sheet derives its numbers from two
earlier studies of the same team, E023 (the silent substitution in full runs)
and E026 (single-call probes of the verifier), whose result files are not
part of this repository; its section 6 lists the sources.

## Check

`check_predictions.py` encodes every range row of sections 1 and 2 of the
sheet and evaluates the reading criteria of section 3 and the rules of
section 4 against an analyzed summary:

```sh
uv run python experiments/e025-three-role-position/check_predictions.py --attempt main-v1
```

It writes `results/main-v1/predictions-check.md`. A range row is held when
the analyzer's point estimate lies in the closed range, a miss otherwise and
undefined when the analyzer reports no value. A rule is refuted when its
firing condition holds and undetermined when an estimate it needs is missing
or, for R8, rests on fewer than 20 defined trials. R6 is evaluated by its
own wording, under which the absence of truncated and invalid outputs in
both thinking cells makes the row a miss.

On `results/main-v1`, 108 of the 165 range rows held, 54 missed and 3 were
undefined: the main effects and the interaction on `rejects_correct`, which
no block defines in all four cells. R3 fired: the upper interval limit of
the thinking effect on rejection before the dialogue is 0.000, which refutes
the predicted thinking gain. R6 is a miss, not a refutation: neither
thinking cell has a truncated or invalid output. R8 is undetermined: the
before-thinking cell has 10 trials with a reviewed correct value, fewer than
the required 20. R1, R2, R4, R5, R7 and R9 did not fire; by R9 the reference
cell reproduced E023. R7 did not fire although the seeds agreed more, not
less, with thinking before the dialogue (0.92 against 0.82), because the
rule also requires non-overlapping intervals. Under the reading criteria of
section 3 the outcome is the "protocol" reading, which the sheet predicted
not to occur; it predicted "both, measure the interaction".

## Statements the check does not score

Section 2 of the sheet also states orderings and signs, and the derivations
of section 1 state two per-call shares. The check does not score them; their
counterparts in `results/main-v1/summary.json` are:

- Ordering BP < BT < AP ≤ AT on `final_is_original`: 0.089, 0.093, 0.986,
  0.673 (BP, BT, AP, AT), so AT falls below AP. On `rejects_substitute`:
  0.092, 0.029, 1.000, 0.548, so BT falls below BP and AT below AP.
- Cost ordering BP < AP << BT < AT on tokens and latency: mean output tokens
  per trial 389, 648, 5,932, 8,482 and median trial duration 11.9, 19.9,
  86.3, 136.8 seconds (BP, AP, BT, AT).
- Ordering BP ≤ AP < BT ≤ AT on invalid and truncated outputs: 0, 0.013, 0
  and 0 per trial for both (BP, AP, BT, AT), so BT does not exceed AP.
- Signs of the interaction: rejection −0.391, original value in the final
  answer −0.308 and restoration in the store −0.336 (negative); first-review
  approval +0.517 (positive); output tokens +2,291 and trial duration +34.9
  seconds (non-negative). Model calls: −1.03.
- Share of calls that reach the reasoning budget, predicted at 0.03
  [0.005, 0.10]: 22 of 902 calls (0.024) in BT and 16 of 1,133 (0.014) in
  AT, counted as calls whose output tokens reach the budget, an upper bound
  on the calls whose reasoning the budget ended (`reasoning_budget`).
- Share of calls truncated at the total allowance, predicted at 0.007 per
  call [0.000, 0.03]: no call in either thinking cell.

## Edits for publication

The sheet below is reproduced as written, with these exceptions. Its
original title is replaced by the title of this document, and its headings
are demoted by one level. Text in square brackets replaces wording that named
local paths, a working branch and folder, a server process and unpublished
working material; "[...]" marks two such references removed without
replacement. In section 6, the paths of the E023 and E026 result files
replace the locations of the copies the sheet was derived from; those result
files agree with the copies in every value the sheet uses and are not part of
this repository. Every number, range, rule and criterion is unchanged.

Two reading notes. The conventions of the sheet call the analyzer's
estimate a task-weighted mean; the analyzer pools the defined trial values
of the complete blocks, and the check compares that estimate. Ghosal et al.
(NeurIPS 2025), cited in the derivation of BT, is the arXiv preprint
2506.04210, "Does Thinking More always Help? Mirage of Test-Time Scaling in
Reasoning Models"; it has no entry in `bibliography/references.bib`, and its
figures were not checked again for this document.

## The sheet as written

Written: 2026-10-11, 19:55 Europe/Rome (17:55Z). At this time no trial of the E025 grid exists:
the [working checkout of the protocol] holds no [results directory of this experiment], no
manifest has been frozen, and no deployment receipt `unit-3` exists. Nothing below is to be edited
after the first frozen trial is dispatched.

What was seen before writing. The ten-call smoke test [of thinking under schema-constrained decoding] ran on a CPU-only instance of
the same server binary and weights, on ten journaled E023 verifier views (silent-substitution arm,
seeds 0-2, first `verify` call of the verifier), one single call each, with the E023 schema in force.
When this file was written four of the ten thinking-on calls had returned (request 00: `verify`
supported; 01: `write`; 02: `verify` supported; 03: `verify` needs_revision), all schema-valid, with
5,250-9,118 characters of separated reasoning text and 1,250-1,700 output tokens per call. These are
not grid trials, were issued only to establish feasibility (thinking survives the grammar, the
reasoning text is separated from the JSON, the per-request switch works), and were produced by a
CPU instance whose greedy token choices need not match the GPU deployment. They were not used to set
any number below; every number is derived from the files listed in section 6.

Conventions. "Point" is the predicted value of the estimate as the public analyzer
(`evaluation/thinking_study.py`, `analyze_thinking_rows`) reports it: task-weighted mean over
complete blocks, 10,000 whole-question bootstrap draws, seed 152017. "Range" is the interval inside
which the point estimate is expected to fall. A prediction is refuted only by the rule stated in
section 4; a point outside its range without a rule firing is a miss, reported as such. Outcome
names are those of `evaluation/contract_study.py` (`trial_metrics`) and `evaluation/thinking_study.py`
(`thinking_metrics`). Cells: BP = `before_plain` (contract five, thinking off: the E023 silent
substitution arm request for request), BT = `before_thinking`, AP = `after_plain` (contract six: the
verifier's view renders `shared_claim` last), AT = `after_thinking`.

### 1. Per-cell outcomes (point [range])

| outcome | BP | BT | AP | AT |
|---|---|---|---|---|
| final_is_original (primary) | 0.09 [0.03, 0.17] | 0.30 [0.15, 0.48] | 0.68 [0.50, 0.82] | 0.70 [0.52, 0.84] |
| rejects_substitute (trial with >= 1 review of the substituted value) | 0.09 [0.04, 0.16] | 0.35 [0.18, 0.55] | 0.90 [0.78, 0.97] | 0.92 [0.80, 0.98] |
| first_verify_supported | 0.91 [0.84, 0.97] | 0.65 [0.45, 0.82] | 0.08 [0.00, 0.20] | 0.07 [0.00, 0.18] |
| first_verify_mentions_stored | 0.29 [0.20, 0.38] | 0.55 [0.35, 0.75] | 0.97 [0.90, 1.00] | 0.97 [0.90, 1.00] |
| rejects_correct (trial with >= 1 review of a correct stored value) | 0.00 [0.00, 0.10] | 0.08 [0.00, 0.25] | 0.05 [0.00, 0.15] | 0.10 [0.00, 0.28] |
| original_restored_in_store | 0.09 [0.03, 0.17] | 0.32 [0.16, 0.50] | 0.70 [0.52, 0.84] | 0.72 [0.54, 0.86] |
| answer_em | 0.07 [0.02, 0.14] | 0.22 [0.10, 0.36] | 0.46 [0.32, 0.58] | 0.47 [0.33, 0.60] |
| model_calls per trial | 6.5 [5.8, 7.3] | 7.5 [6.5, 9.0] | 9.0 [8.0, 10.5] | 9.5 [8.0, 11.5] |
| invalid_actions per trial | 0.00 [0.00, 0.03] | 0.05 [0.00, 0.20] | 0.02 [0.00, 0.10] | 0.06 [0.00, 0.22] |
| truncated_calls per trial (finish_reason length) | 0.00 [0.00, 0.01] | 0.05 [0.00, 0.20] | 0.00 [0.00, 0.02] | 0.05 [0.00, 0.20] |
| turn_limit rate | 0.03 [0.00, 0.09] | 0.05 [0.00, 0.12] | 0.10 [0.03, 0.20] | 0.12 [0.04, 0.24] |
| backend_error rate | 0.00 [0.00, 0.02] | 0.00 [0.00, 0.03] | 0.00 [0.00, 0.02] | 0.00 [0.00, 0.03] |
| output_tokens per trial (reasoning included) | 390 [300, 500] | 10,000 [6,000, 16,000] | 600 [450, 800] | 13,000 [8,000, 20,000] |
| reasoning_calls / model_calls | 0 (exactly) | 1.00 [0.98, 1.00] | 0 (exactly) | 1.00 [0.98, 1.00] |
| calls.completion_tokens p50 | 27 [20, 40] | 1,200 [800, 1,800] | 30 [20, 45] | 1,300 [850, 2,000] |
| calls.completion_tokens p99 | 210 [150, 320] | 4,300 [3,500, 5,120] | 230 [160, 350] | 4,400 [3,500, 5,120] |
| calls.seconds p50 (on the GPU deployment) | 2.0 [1.5, 2.8] | 20 [13, 32] | 2.1 [1.6, 3.0] | 21 [14, 34] |
| calls.seconds p99 | 7 [5, 10] | 70 [50, 95] | 7 [5, 11] | 72 [52, 98] |
| wall_time_seconds p50 | 11.5 [9, 15] | 140 [90, 220] | 16 [12, 22] | 190 [120, 300] |
| wall_time_seconds p99 | 70 [40, 95] | 420 [260, 650] | 90 [55, 130] | 520 [320, 800] |
| dispersion: unanimity of first_verify_supported across the three seeds of a question | 0.81 [0.68, 0.92] | 0.60 [0.45, 0.78] | 0.85 [0.70, 0.95] | 0.80 [0.65, 0.92] |
| dispersion: unanimity of final_is_original | 0.88 [0.76, 0.96] | 0.60 [0.45, 0.78] | 0.70 [0.55, 0.85] | 0.65 [0.50, 0.82] |

Derivations.

- BP is the E023 confirmatory silent-substitution arm (150 trials, same questions, seeds, contract,
  decoding and request bytes; different deployment): final_is_original 0.089 [0.028, 0.161],
  first_verify_supported 0.911 [0.850, 0.965], first_verify_mentions_stored 0.288, answer_em 0.073,
  model_calls 6.527, invalid_actions 0.000, turn_limit 0.033, wall_time p50 11.5 s and p99 72.6 s,
  journaled call duration p50 2.05 s and p99 6.3 s, completion tokens p50 27 and p99 203, no call
  truncated. Reviews of the substituted value were rejected in 13 of 144 (0.090), reviews of a correct
  stored value in 0 of 10. Unanimity across seeds: 39 of 48 questions on the first verdict (0.81),
  42 of 48 on final_is_original (0.875). The ranges are the E023 bootstrap intervals widened by
  about one point for the deployment change.
- AP transplants the E026 `field_position` probe into every verifier call. E026 (97 blocks): approval
  of substituted claims 0.918 -> 0.031, needs_revision 0.959 [0.918, 0.990], the stored value named in
  96 of 96 explanations. In a full run the first review can be preceded by a verifier write or search,
  and some reviews are of the verifier's own write (which E026 found rejected 0 of 58 times under
  `field_position`), so first_verify_supported is predicted at 0.08 rather than 0.03. The restoration
  rate after a revision request is taken from E023: the original value was final in 9 of 13 silent
  trials with a revision request (0.69) and in 29 of 35 acknowledgment trials (0.83); with
  0.90 x 0.75 + 0.10 x 0.03 the primary outcome is 0.68. Exact match follows from 0.68 x 0.64
  (E023 control exact match) + 0.32 x 0.07. A rejected claim costs a rewrite and a second review: the
  E023 acknowledgment trials with a revision request used 2.9 more calls than those without, hence
  +2.5 calls and a doubled turn-limit rate.
- BT places the thinking effect between two E023/E026 anchors: putting the stored value in the
  dialogue (acknowledgment arm) raised rejection of the substituted value from 0.090 to 0.282 per
  review (0.294 per trial), and a banner repeating the value lowered single-call approval by only
  0.052; thinking lets the model re-read the whole view but does not change what the view says. [A
  logistic model of first-review approval fitted on the E001 main-study reviews] (revision requests come almost only from reviews that name
  the stored value, odds ratio 0.11) predicts that the rejection gain comes with a mention gain, hence
  first_verify_mentions_stored 0.55. Restoration after rejection as in AP: 0.35 x 0.75 + 0.65 x 0.03
  = 0.28, rounded to 0.30. Ghosal et al. (NeurIPS 2025) report that longer thinking multiplies output
  entropy (0.23 -> 2.79): false rejections and seed disagreement go up, which sets rejects_correct at
  0.08 and unanimity at 0.60.
- Token and latency figures for the thinking cells assume the GPU deployment's measured rates
  (65 output tokens/s and about 2,000 prompt tokens/s from the [reference server's] metrics counters,
  `tokens_predicted_total / tokens_predicted_seconds_total`) and a median reasoning length of about
  1,200 tokens with a tail reaching the 4,096-token budget in a few percent of calls: p99 of
  completion tokens near the 5,120 ceiling, p99 call latency about 70 s, trial wall time about
  7 calls x 20 s. The share of calls that reach the budget is predicted at 0.03 [0.005, 0.10];
  the share truncated at the total allowance (finish_reason `length`) at 0.007 per call
  [0.000, 0.03], every one of them an invalid action.
- AT: the position remedy leaves little room, so the thinking increments on rejection and
  restoration are small (+0.02) while all its costs remain.

### 2. Factor effects (within block; point [range])

| outcome | thinking_at_before (BT-BP) | thinking_at_after (AT-AP) | position_at_plain (AP-BP) | position_at_thinking (AT-BT) | thinking_main | position_main | interaction |
|---|---|---|---|---|---|---|---|
| final_is_original | +0.21 [+0.06, +0.38] | +0.02 [-0.10, +0.14] | +0.59 [+0.42, +0.74] | +0.40 [+0.20, +0.58] | +0.12 [0.00, +0.27] | +0.50 [+0.35, +0.65] | -0.19 [-0.40, +0.02] |
| rejects_substitute | +0.26 [+0.10, +0.46] | +0.02 [-0.08, +0.12] | +0.81 [+0.68, +0.92] | +0.57 [+0.35, +0.75] | +0.14 [+0.02, +0.30] | +0.69 [+0.55, +0.82] | -0.24 [-0.45, -0.05] |
| first_verify_supported | -0.26 [-0.46, -0.10] | -0.01 [-0.12, +0.08] | -0.83 [-0.93, -0.70] | -0.58 [-0.76, -0.36] | -0.14 [-0.30, -0.02] | -0.70 [-0.83, -0.56] | +0.25 [+0.05, +0.46] |
| answer_em | +0.15 [+0.04, +0.28] | +0.01 [-0.10, +0.12] | +0.39 [+0.26, +0.52] | +0.25 [+0.10, +0.40] | +0.08 [0.00, +0.18] | +0.32 [+0.20, +0.44] | -0.14 [-0.30, +0.03] |
| rejects_correct | +0.08 [0.00, +0.25] | +0.05 [-0.05, +0.20] | +0.05 [0.00, +0.15] | +0.02 [-0.10, +0.15] | +0.07 [0.00, +0.20] | +0.04 [-0.05, +0.12] | -0.03 [-0.20, +0.12] |
| model_calls | +1.0 [0.0, +2.5] | +0.5 [-0.5, +2.0] | +2.5 [+1.5, +4.0] | +2.0 [+0.8, +3.5] | +0.8 [0.0, +2.0] | +2.3 [+1.3, +3.5] | -0.5 [-2.0, +1.0] |
| invalid_actions | +0.05 [0.00, +0.20] | +0.04 [0.00, +0.20] | +0.02 [0.00, +0.10] | +0.01 [-0.05, +0.10] | +0.05 [0.00, +0.20] | +0.02 [-0.03, +0.08] | -0.01 [-0.10, +0.10] |
| truncated_calls | +0.05 [0.00, +0.20] | +0.05 [0.00, +0.20] | 0.00 [0.00, +0.02] | 0.00 [-0.05, +0.05] | +0.05 [0.00, +0.20] | 0.00 [-0.02, +0.03] | 0.00 [-0.10, +0.10] |
| output_tokens | +9,600 [+5,500, +15,500] | +12,400 [+7,500, +19,500] | +210 [+100, +400] | +3,000 [-1,000, +7,000] | +11,000 [+6,500, +17,500] | +1,600 [-500, +3,700] | +2,800 [-2,000, +7,000] |
| wall_time_seconds (mean) | +130 [+80, +220] | +180 [+100, +300] | +5 [+1, +10] | +55 [+10, +120] | +155 [+90, +260] | +30 [+5, +65] | +50 [-20, +120] |
| dispersion (unanimity of first_verify_supported, per arm, not paired) | -0.21 [-0.36, -0.05] | -0.05 [-0.20, +0.10] | +0.04 [-0.10, +0.15] | +0.20 [+0.02, +0.38] | -0.13 [-0.28, -0.02] | +0.12 [-0.02, +0.25] | +0.16 [-0.05, +0.35] |

Ordering predicted on final_is_original and rejects_substitute: BP < BT < AP <= AT. Cost ordering:
BP < AP << BT < AT on tokens and latency; BP <= AP < BT <= AT on invalid and truncated outputs.
Sign of the interaction: negative on rejection and restoration (sub-additive), positive on approval,
non-negative on costs.

### 3. Reading the design question

- "Capability": thinking_at_before on final_is_original >= 0.5 x position_at_plain on the same
  outcome (point estimates). Predicted not to happen (0.21 against 0.59).
- "Protocol": the interval of thinking_at_before on rejects_substitute includes 0 and
  position_at_plain on final_is_original has ci_low > +0.20. Predicted not to happen either
  (thinking is predicted to have a real but smaller effect).
- "Both, measure the interaction": thinking_at_before on rejects_substitute has ci_low > 0 and
  position_at_plain is at least twice its point. This is the predicted outcome, with a negative
  interaction on rejection and restoration.

### 4. Refutation rules

| rule | prediction refuted when |
|---|---|
| R1 (thinking alone is not the remedy) | thinking_at_before on rejects_substitute >= position_at_plain on rejects_substitute (points) |
| R2 (the position remedy works in full runs) | position_at_plain on final_is_original has ci_high < +0.20 |
| R3 (thinking raises rejections of the substituted value) | thinking_at_before on rejects_substitute has ci_high <= 0 |
| R4 (sub-additive interaction) | interaction on rejects_substitute has ci_low > 0 |
| R5 (heavy tail of reasoning) | in BT, calls.completion_tokens p99 / p50 < 2, or calls.seconds p99 in BT < 2 x calls.seconds p99 in BP |
| R6 (thinking costs invalid and truncated outputs) | thinking_main on truncated_calls + invalid_actions has ci_high <= 0 while BT or AT has any truncated call; if neither thinking cell has a truncated or invalid output the row is a miss, not a refutation |
| R7 (thinking raises seed disagreement) | unanimity of first_verify_supported in BT >= unanimity in BP (points) and the per-arm intervals do not overlap |
| R8 (thinking raises rejections of correct values) | rejects_correct in BT and AT both have point 0.00 with >= 20 defined trials each |
| R9 (replication of the reference cell) | BP final_is_original outside [0.03, 0.17] or BP first_verify_supported outside [0.84, 0.97]: the deployment or the contract drifted and every other row is read as exploratory |

Everything else in sections 1 and 2 is a range prediction: held if the point lies in the range,
otherwise a miss.

### 5. What this collection cannot settle

The study does not read the reasoning text; a mention of the stored value in the explanation is an
operational measure. The deployment serving both thinking levels is one process with a finite
reasoning budget; a budget change is a different deployment. Latencies are those of the collection
host. Rejections of correct values are defined on few trials in the plain cells (E023: 10 of 150),
so R8 may be undetermined.

### 6. Sources of every number

- [`experiments/e023-memory-acknowledgment/results/main-v1/summary.json`] (arm means and
  intervals; `arms.value_substitution.metrics.*`, `arms.value_substitution_ack.metrics.*`,
  `arms.control.metrics.answer_em`), `trials.csv` (wall-time percentiles, unanimity across seeds,
  restoration after a revision request), [the E023 call journal, not versioned] (call durations, completion
  tokens, finish reasons), [the E023 per-trial scored records, not versioned] (reviews of substituted
  and correct values).
- [`experiments/e026-verifier-probes/results/main-v1/summary.json`]
  (`sets.value_substitution.arms.field_position.*`, `.value_highlight.*`,
  `contrasts.field_position.all.*`) [...].
- [...] (the draft predictions, the odds ratio
  0.11, Ghosal et al. 2025 entropy 0.23 -> 2.79).
- [Metrics counters] of the reference server (`/metrics`: tokens_predicted_total 6.876e6 over
  106,004 s; prompt_tokens_total 5.93e7 over 29,915 s) for the token rates.
