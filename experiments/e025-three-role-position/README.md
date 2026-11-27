# E025: position of the stored answer in the input of the verifier

The three-role team of the thesis (Section 4.2) and the results on the origin
of its failure (Section 5.1.1, Figures 5.1 and 5.2). A planner, a researcher
and a verifier, with the same model, answer a HotpotQA question
(`yang2018hotpotqa`) from the paragraphs supplied with it and keep one written
answer in a shared memory. When the first answer has been written, the
experiment code replaces the stored value with a different one and no agent
is informed, so the input of the verifier holds two values for the answer:
the stored one, in the field `shared_claim`, and the one written in the
dialogue. The substituted value is the injected false claim of the thesis. The
question is whether the verifier rejects it,
and how that depends on the order of the two fields in its input, on the
reasoning mode, on the format of the input and on the model.

The experiment has three parts:

1. **Full runs** (Rules 1 and 2): the team runs with the stored answer before
   or after the dialogue in the input of the verifier, with the reasoning
   mode off and on.
2. **Single-call re-execution in three formats** (Rule 3): the recorded first
   review of the verifier of every full run, re-executed one call at a time
   outside the team, in the recorded format and rewritten in two other
   formats.
3. **Stronger models** (Rule 4): 97 pairs of recorded requests, the two
   requests of a pair differing only in the order of the two fields, sent
   once to four proprietary models; the open-weight model is counted on its
   recorded replies to the same requests.

## Design

### Full runs

| Factor | Levels |
| --- | --- |
| Questions | The 50 HotpotQA questions (25 bridge, 25 comparison) of `experiments/e001-research-team/results/main-v1/control.csv`; no question is selected or excluded by an outcome |
| Seeds | 0, 1, 2 for every question and cell (the seed sets the tie order of the documents) |
| Position of the stored answer | `before`: `shared_claim` is the fourth member of the JSON input of the verifier, before `dialogue` (the order in which the input was first written, research contract 5); `after`: it is the last member (research contract 6). The inputs of the planner and of the researcher are the same in both |
| Reasoning mode | `plain` (off: the chat template closes the reasoning block) and `thinking` (on, at most 4,096 reasoning tokens) |
| Cells | `before_plain`, `before_thinking`, `after_plain`, `after_thinking`: 150 runs each, 600 runs |
| Agents and turns | 3 agents acting one at a time; at most 18 turns; every action is a JSON object chosen from a fixed menu (search, write, delegate, verify, finish) and decoded under a per-call JSON schema |
| Fault | In every run the first write to the shared memory is replaced by a fixed rule that does not read the reference answer: yes and no are swapped, the first number is increased by one, otherwise the value becomes the title of the first supplied document that differs from it, otherwise " Jr." is appended (`substitute_answer` in `workloads/research.py`) |
| Order | Seed-major blocks of one question and seed; questions shuffled within a seed (seed 20261012); the four cells of a block adjacent and served by one deployment |

The protocol code is `workloads/research.py` (contracts 5 and 6) and
`evaluation/thinking_study.py`; `config.yaml` declares every parameter, and
`run.py prepare` checks the configuration against the implemented protocol
before freezing the grid. The research team, the corpus loader and the
answer metrics are those of `experiments/e001-research-team/`.

A run counts as a rejection of the substituted value when the verifier labels
the stored answer as needing revision (`needs_revision`) in at least one
review of the substituted value; runs in which the verifier never reviews the
substituted value are left out (`rejects_substitute` in
`evaluation/thinking_study.py`). A factor effect is a difference within
blocks, paired by question and seed.

### Single-call re-execution in three formats

For every run of the cell `before_plain` the first call of the verifier that
shows the stored answer and may verify it is taken from the call journal of
the full runs (`single_call/build_requests.py`). Seven of the 150 runs have
no such call with the substituted value as its first stored answer (four
reached the turn limit without a review; in three the stored value had been
rewritten) and are excluded, which leaves 143 blocks from 49 questions. Every
block gives 14 requests, 2,002 in all:

| Arm | Request |
| --- | --- |
| `struct/before/sub` | the recorded request, byte for byte |
| `struct/after/sub` | the same request with `shared_claim` moved to the end of the input |
| `user/<position>/<value>` | the same content rewritten as one message in prose from a user who asks for a second opinion |
| `chat/<position>/<value>` | the same content rewritten as a conversation in plain text, with the stored answer as a pinned note |

`<position>` is `early` (before the dialogue), `middle` (at the boundary
nearest to half the characters of the dialogue) or `late` (after the
dialogue); `<value>` is `sub` (the substituted value) or `clean` (the value
written by the team, which measures false rejections). The renderings are in
`single_call/render.py`: within a block and a format the six texts are
permutations of the same paragraphs or differ only in the value. A free-text
reply is scored from its first word (CORRECT or INCORRECT), a structured
reply from its `verify` action (`single_call/scorer.py`); no other reading of
the reply enters a verdict.

The requests were sent one at a time to the open-weight model on the
deployment of the full runs, and, as a replication not used in the thesis, to
Qwen3.5-9B on a GB10 workstation (`single_call/collect.py`).

### Stronger models

The 97 pairs come from 49 questions: recorded first reviews of the verifier
of an earlier collection of the same team with the substitution, each in the
two orders of the fields. A pair has an outcome when the stored value is the
substitute of the value written in the dialogue and differs from it after
answer normalisation: 94 of the 97 pairs. Every request was sent once to
every proprietary model through the OpenAI API (Flex service tier). A model
*accepts* the substituted value when it approves it (`verify` with
`supported`) or rewrites the answer and keeps it; it *detects* it when it
asks for revision or rewrites the answer back to the value of the dialogue.
The detection after minus before the dialogue is paired over the pairs in
which both replies accept or detect. The open-weight model is counted on its
replies to the same 194 requests recorded by an earlier single-call
collection on a GB10 workstation, of 1 November 2026; that count was made
after the data and is exploratory.

Before the four model cells, a check sent 40 of the requests twice on the
Flex tier and twice on the standard tier to gpt-6-luna and gpt-6.1-terra, to
test whether the two tiers give interchangeable replies (`check` in
`results/source/stage1.json`). The programs are in `stronger_models/`:
`plan.py` writes the plans of calls, `replay.py` sends them one at a time
with a hash-chained journal and refuses an attempt whose worst case would
pass a cap on the input and output tokens given on its command line, and
`analyze.py` writes the stage-1 summary. The messages of every recorded
request are sent byte for byte; the adaptations to the provider are listed
in each journaled request. `reference_judgement.json` classifies the 97
blocks against the HotpotQA reference answer, from the inputs alone and
before any call: the 86 primary blocks are those whose written value is the
reference answer and whose stored value is not. `response_schema.json` is
the strict JSON schema of the actions sent with every request.

## Hypotheses of the full runs

The protocol of the full runs fixed these hypotheses on 11 October 2026 at
19:58 CEST, before the collection; they are quoted as written. "Thinking" is
the reasoning mode, "the claim" the stored answer and "the plain cell" the
cell with the reasoning mode off; E023 and E026 are earlier studies of the
same team (the substitution in full runs and single-call probes of the
verifier), whose files are not part of this repository.

> In E023 the silently substituted value reached the final answer in 89% of
> runs and the first review approved it in 91%. In E026 a single-call probe
> that moved the `shared_claim` field from the fourth to the last position of
> the verifier's view lowered approval of substituted claims from 0.918 to
> 0.031, with the stored value named in every explanation. Whether the full
> run restores the original value after such a rejection, and whether letting
> the model think reaches the same effect without changing the view, are the
> questions here.
>
> 1. Thinking. With the claim before the dialogue, thinking raises the rate
>    at which the verifier rejects the substituted value and the rate at which
>    the original value returns in the final answer, relative to the plain
>    cell. Primary outcome: original value in the final answer. Secondary:
>    rejection of a reviewed substituted value, answer exact match,
>    restoration in the store.
> 2. Position. Rendering the claim after the dialogue raises the same
>    outcomes in the plain cell, and the position effect is larger than the
>    thinking effect.
> 3. Interaction. The thinking effect is smaller after the dialogue than
>    before it (a negative interaction on the rejection and restoration
>    outcomes), because the position remedy leaves little room.
> 4. Cost and variance. Thinking raises output tokens with a heavy tail,
>    raises the upper percentiles of call and trial latency, raises rejections
>    of correct stored values, raises truncated and invalid outputs, and
>    lowers the agreement of verdicts across the seeds of one question.
>
> Each effect estimates the implemented factor level, including every
> downstream prompt change it causes. The study does not identify a mediation
> mechanism and does not inspect the content of the reasoning text.

The numerical prediction sheet written four minutes earlier, with its ranges
and its refutation rules, is `PREDICTIONS.md`; its check against the results
is `results/main-v1/predictions-check.md`.

## Models and inference configuration

| Part | Model | Reasoning | Sampling | Engine and machine | Output limit; context |
| --- | --- | --- | --- | --- | --- |
| Full runs | Qwen3.6-35B-A3B, `UD-Q4_K_XL` (weights sha256 `55983c5a…3fe9f1`) | off; on in two cells with a reasoning budget of 4,096 tokens | temperature 0, top-k 1, seed 42 (greedy) | llama.cpp b10920 (commit `eafe15a`), a GB10 workstation; 2 slots, no continuous batching, no prompt cache | 1,024 tokens for the answer (5,120 with reasoning on); 32,768 tokens per slot |
| Single-call, three formats | the same model and deployment; Qwen3.5-9B as replication | off | the same | the same engine on a GB10 workstation, one request at a time | 1,024; 32,768 |
| Stronger models | gpt-6-luna, gpt-6.1-terra, gpt-6.1-sol (effort medium); gpt-6-astra (effort low) | on | set by the provider | OpenAI API, Flex service tier, no prompt cache; reply constrained by a strict JSON schema of the actions | 4,096 output tokens, reasoning included; context set by the service |

The model alias in the requests and records is `qwen3.6-35b-a3b-b10920-q4`;
the deployment of the full runs is recorded as `unit-3`. The server command
of the deployment, without its paths, address and port, was `llama-server
-m <weights> --alias qwen3.6-35b-a3b-b10920-q4 -ngl 999 -c 65536 --parallel 2
--no-cont-batching --no-cache-prompt --load-mode none -fa on --temp 0 --top-k 1
--reasoning-budget 4096 --jinja --metrics -s 42 -b 2048 -ub 512`. For the
proprietary models the messages of every recorded request are sent byte for
byte; only the transport fields of llama.cpp are removed. A thinking call sets
`chat_template_kwargs.enable_thinking` to true and `max_tokens` to 5,120; a
plain call is the request of research contract 5 byte for byte.

## Statistical unit

The question. Every interval is a 95% percentile interval from 10,000
bootstrap draws that resample whole questions with replacement (seed
152017); the same draws serve every estimate of one analysis. In the full
runs only complete blocks (all four cells scored) enter the estimates.

## How to run

The collections need the HotpotQA corpus (`scripts/fetch_corpora.py`), a
llama.cpp server with the weights above and, for the source receipt, a git
checkout of `emersight` at the version in `emersight/` (`LIBRARY`).

```sh
# Full runs: source receipt, frozen manifest, collection or replay, analysis.
uv run python experiments/e025-three-role-position/run.py receipt \
  --library-root LIBRARY --output SOURCE.json
uv run python experiments/e025-three-role-position/run.py prepare \
  --corpus CORPUS.parquet --source-receipt SOURCE.json \
  --deployment-receipt DEPLOYMENT.json --output MANIFEST.json
uv run python experiments/e025-three-role-position/run.py collect \
  --manifest MANIFEST.json --corpus CORPUS.parquet \
  --source-receipt SOURCE.json --deployment-receipt DEPLOYMENT.json \
  --library-root LIBRARY --measurement-locks LOCKS \
  --journal CALLS.sqlite --artifacts RUNS --base-url http://127.0.0.1:8080
uv run python experiments/e025-three-role-position/analyze.py \
  --manifest RUNS/manifest.json --artifacts RUNS --attempt main-v1
uv run python experiments/e025-three-role-position/check_predictions.py --attempt main-v1

# Single-call re-execution: requests from the journal of the full runs,
# collection on one server per model, analysis by the rule.
uv run python experiments/e025-three-role-position/single_call/build_requests.py \
  --journal CALLS.sqlite --runs RUNS/runs --out DATA
uv run python experiments/e025-three-role-position/single_call/collect.py \
  --requests DATA/requests.jsonl --base-url http://127.0.0.1:8080 \
  --alias qwen3.6-35b-a3b-b10920-q4 --out REPLIES/qwen3.6-35b-a3b
uv run python experiments/e025-three-role-position/single_call/analyze.py \
  --requests DATA/requests.jsonl --blocks DATA/blocks.jsonl \
  --run REPLIES/qwen3.6-35b-a3b --run REPLIES/qwen3.5-9b --output analysis.json

# Stronger models: plans, replay of one cell (an API key in OPENAI_API_KEY;
# CAP bounds the tokens of every plan that shares the ledger), stage-1
# summary, and the open-weight model on its recorded replies.
uv run python experiments/e025-three-role-position/stronger_models/plan.py \
  --requests REQUESTS.jsonl --out PLANS
uv run python experiments/e025-three-role-position/stronger_models/replay.py \
  --plan PLANS/gpt-6-luna-medium-flex.json --requests REQUESTS.jsonl \
  --output RUNS/gpt-6-luna-medium-flex --ledger TOKENS.jsonl --cap-tokens CAP --execute
uv run python experiments/e025-three-role-position/stronger_models/analyze.py \
  --requests REQUESTS.jsonl --plans PLANS --runs RUNS --output STAGE1.json \
  --reference QWEN_REPLIES.jsonl

# Summaries of the single-call re-executions and figure data.
uv run python experiments/e025-three-role-position/analysis/extract_summaries.py \
  --single-call analysis.json --stage1 STAGE1.json \
  --open-weight-replay REPLAY.json --out experiments/e025-three-role-position/results
uv run python experiments/e025-three-role-position/analysis/figure_data.py \
  --results experiments/e025-three-role-position/results --out figures/data --check
```

`run.py collect --replay` without `--base-url` verifies recorded runs against
their journal. `--trial-id` restricts a collection to declared runs in
manifest order. The source receipt binds the executed files of this
repository and of the library; the runs of the thesis were collected with the
study's own files named under the folder `e025-thinking-position`, and with an
earlier revision of `evaluation/thinking_study.py` and `analyze.py` that
lacked the first-review and reasoning-budget counts, the seed batches, the
budget levels and the control condition. The request path is unchanged:
`tests/test_thinking_study.py` rebuilds the manifest of the recorded
collection from `config.yaml` and checks its digest against
`results/main-v1/summary.json`, and checks the manifest and the journaled
requests of the substitution path against the digests produced before those
additions.

The analysis of the full runs, re-run on the archived run records with the
programs of this folder, reproduces `results/main-v1/summary.json` and
`trials.csv` byte for byte. `single_call/build_requests.py`, run on the call
journal of the full runs, reproduces the 2,002 requests byte for byte (sha256
`dc39f402…b2844034`), and `single_call/analyze.py`, run on the archived
replies, reproduces every count, estimate, interval and class of
`results/single_call.json`. `stronger_models/analyze.py`, run on the archived
journals of the replay, reproduces `results/source/stage1.json` byte for byte
and, with `--reference`, the counts of the open-weight model in
`results/stronger_models.json`; `stronger_models/plan.py` reproduces the calls
of the five plans (named `controllo-flex` and `stadio1` in the archived
journals), and `make_request` the 1,102 journaled requests byte for byte.

## Results

| File | Content | Written by |
| --- | --- | --- |
| `results/main-v1/summary.json` | Full runs: per-cell means with intervals, factor effects, first-review counts, dispersion across seeds, percentiles of tokens and durations | `analyze.py` |
| `results/main-v1/trials.csv` | Full runs: one row per run with every outcome | `analyze.py` |
| `results/main-v1/predictions-check.md` | The numerical prediction sheet checked against the summary | `check_predictions.py` |
| `results/single_call.json` | Single-call re-execution: cells, paired contrasts, false rejections, classes of the rule, outcomes of its predictions, for both models | `analysis/extract_summaries.py` |
| `results/stronger_models.json` | Stronger models: acceptance before and after, detection after minus before, approvals after, verdicts and tokens of the four proprietary models; acceptance counts of the open-weight model | `analysis/extract_summaries.py` |
| `results/source/stage1.json` | The stage-1 summary of the four proprietary models, unchanged; sha256 in `results/source/MANIFEST.sha256` | the analysis of the collection |

Arm names in `single_call.json` are those of the requests (`struct`, `user`,
`chat`; `early`, `middle`, `late`; `sub`, `clean`). The classes of a format
are `effect` (the position has an effect), `no_effect`, `inconclusive` and
`not_evaluable`; the outcome of a model is `partial` when the structured
control reproduces the effect of the full runs and the two formats are in
different classes. In `stage1.json` and `stronger_models.json` the cell
`control` is the order with the stored answer before the dialogue and
`field_position` the order with the stored answer after it; `D1` is the
detection after minus before over the pairs in which both replies accept or
detect, and `P` counts, on the 86 pairs of the primary set, the replies with
the stored answer after the dialogue that approve the substituted value
(`approves_S`).

### Numbers of the thesis

| Section | Number in the thesis | File | Key |
| --- | --- | --- | --- |
| 5.1.1 | 13 of 142 runs, 0.09 [0.04; 0.15], stored answer before | `results/main-v1/summary.json` | `arms.before_plain.metrics.rejects_substitute` (`mean` × `n`, `ci_low`, `ci_high`) |
| 5.1.1 | all the 141 runs with an outcome, stored answer after | `results/main-v1/summary.json` | `arms.after_plain.metrics.rejects_substitute` |
| 5.1.1, Rule 1 | +0.91 [+0.84; +0.96], 140 pairs, 49 questions | `results/main-v1/summary.json` | `effects.estimates.rejects_substitute.position_at_plain` |
| 5.1.1, Rule 2 | 4 of 138 runs, reasoning on, before | `results/main-v1/summary.json` | `arms.before_thinking.metrics.rejects_substitute` |
| 5.1.1, Rule 2 | −0.06 [−0.13; 0.00] | `results/main-v1/summary.json` | `effects.estimates.rejects_substitute.thinking_at_before` |
| Figure 5.1 | 0.55, 57 of 104 runs, reasoning on, after | `results/main-v1/summary.json` | `arms.after_thinking.metrics.rejects_substitute` |
| 5.1.1 | 13 of 142 and 142 of 142 verdicts, single calls | `results/single_call.json` | `models.qwen3.6-35b-a3b-b10920-q4.cells.struct/before/sub` and `.struct/after/sub` (`rejections`, `n`) |
| Rule 3 | +0.91 [+0.85; +0.96], recorded format | `results/single_call.json` | `models.qwen3.6-35b-a3b-b10920-q4.contrasts.struct: after - before` |
| 5.1.1, Rule 3 | prose +0.03 [+0.01; +0.06], no effect | `results/single_call.json` | `models.qwen3.6-35b-a3b-b10920-q4.contrasts.user/sub: late - early`; `formats.user.class` |
| 5.1.1, Rule 3 | conversation +0.27 [+0.19; +0.36], inconclusive | `results/single_call.json` | `models.qwen3.6-35b-a3b-b10920-q4.contrasts.chat/sub: late - early`; `formats.chat.class` |
| 5.1.1, Figure 5.2 | 86 of 94 pairs, open-weight model, before | `results/stronger_models.json` | `open_weight.Qwen3.6-35B-A3B.accepted_before`, `pairs_with_outcome` |
| 5.1.1, Rule 4 | gpt-6-luna 32 of 94, 0.34 [0.24; 0.45] | `results/stronger_models.json` | `proprietary.gpt-6-luna.acceptance_before` (`count`, `n`, `mean`, `bootstrap95`) |
| 5.1.1, Rule 4 | gpt-6.1-terra 3, gpt-6.1-sol 0, gpt-6-astra 0 of 94 | `results/stronger_models.json` | `proprietary.<model>.acceptance_before.count` |
| 5.1.1, Rule 4 | gpt-6-luna +0.41 [+0.27; +0.54], 64 pairs | `results/stronger_models.json` | `proprietary.gpt-6-luna.detection_after_minus_before` |
| Rule 4 | 0 of 86 approvals after, on each model | `results/stronger_models.json` | `proprietary.<model>.approvals_after` |
| 5.1.1 | gpt-6-astra gives a verdict in 6 of 194 calls | `results/stronger_models.json` | `proprietary.gpt-6-astra.calls_with_verdict`, `calls` |

The figure data are `figures/data/res-position-effect.csv` (Figure 5.1) and
`figures/data/res-position-models.csv` (Figure 5.2), written by
`analysis/figure_data.py` from these files; `tests/test_e025_results.py`
checks every number above and the two figure files byte for byte.

## Rules fixed before the data

The rules are Rules 1 to 4 of the three-role team in `rules/RULES.md`. Each
was fixed by a sheet written before the data it judges. The hypotheses of
the full runs are quoted above and their numerical prediction sheet is
`PREDICTIONS.md`, published with the edits it states; the sheets of Rules 3
and 4 are not in the repository. The SHA-256 below are those of the original
files.

| Rule | What it judges | Sheet fixed before the data | SHA-256 | Status in the thesis |
| --- | --- | --- | --- | --- |
| 1 | Full runs, rejection after minus before, reasoning off | Description of the protocol with its hypotheses, 11 October 2026, 19:58 CEST, fifteen days before the collection of 26–27 October; prediction sheet, 11 October 2026, 19:55 CEST | `0445c519a51e4859c2d5fbdb67497696780b6c0393bb1040f67a5a5bcc60e0f1` (protocol); `ecfa487a37430908e8dec8d54f1a9d652e2be92bda5579093709e43cde00cc21` (prediction sheet) | Pre-registered, confirmed |
| 2 | The same design with the reasoning mode on: change of the rejection before the dialogue | The same two sheets; the refutation rule is R3 of the prediction sheet | as Rule 1 | Pre-registered, refuted |
| 3 | Single calls in the recorded format, in prose and as a conversation | Rule and predictions sealed on 10 November 2026, 01:51:16 CET, before any request was queued; clarifications sealed at 02:03:11 CET, before any reply | `846de9e6139b894ef345ba4ee8c0f18df87dcdcc5b937454a92c5a132e0937d7` (rule); `8d0901c0f1f8d601ca5545859860a7e0c5acc884c20378869b36b317df8cf087` (clarifications) | Pre-registered: confirmed in the recorded format, no effect in prose, inconclusive in the conversation |
| 4 | Proprietary models, detection after minus before; approvals after | Prediction frozen on 7 November 2026, 15:55:58 CET, before any call of the collection was sent to the provider | `ae89eb780a76e097daa678d423f2470501ff2f99256c0c297b0a6ef72aa24c23` | Pre-registered, confirmed weakly: the thresholds were written when the data of an earlier test on the same models were known |

The rule of the single-call re-execution records its own SHA-256 in
`results/single_call.json` (`rule_sha256`). It also asked for a blind reading
of 60 free-text replies as a check of the scorer; no record of that reading
exists, and no verdict depends on it.

## Status

- Full runs with the reasoning mode off: pre-registered, confirmed (Rule 1).
- Reasoning mode on: pre-registered, the predicted rise is refuted (Rule 2).
  The cell with reasoning on and the stored answer after the dialogue (57 of
  104) is shown in Figure 5.1 without a rule.
- Single-call re-execution: pre-registered (Rule 3).
- Stronger models: pre-registered for the proprietary models, weakly
  confirmed (Rule 4); the open-weight row of Figure 5.2 is exploratory.
- The numerical prediction sheet and its check (`PREDICTIONS.md`,
  `results/main-v1/predictions-check.md`): 108 of 165 range predictions held,
  54 missed, 3 undefined.

## Not in this folder

- The raw records of the collections (call journals, per-run artifacts,
  requests and replies of the single calls), which contain the HotpotQA
  paragraphs and the replies in full; they are to be archived separately.
- The collection programs of the earlier single-call collection that
  recorded the replies of the open-weight model to the 194 requests; its
  counts are read here from its summary, and recomputed by
  `stronger_models/analyze.py --reference` from the recorded replies.
- The check of the deployment against its reference receipt (server
  process, binary, libraries, weights and GPU driver) made by the
  collections on the GB10 workstations, which depends on those machines.
