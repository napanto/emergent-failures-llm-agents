# E035: shared-board population with a false version

How a false version of one fact, given to one agent, propagates through a
population of identical agents that share a board of reports, whether the
interaction graph identifies it, and whether withholding the reports that carry
it at delivery brings the correct answers back. Thesis sections: 4.4.1 (setup),
5.2.1 (loss of correct answers, its two forms, controls on the reasoning mode),
5.3 (propagation model and its predictions), 5.4.1 (identification from the
interaction graph, and the variant with addressed messages) and 5.4.2 (withholding at delivery, the two-holders rule given
to the agents, the true version in minority, two sources of the same false
sentence). The steering conditions of Section 5.5.2 are in
`experiments/e054-activation-steering/`.

## Design

- **Population.** N identical agents (30; 60 or 100 in a few conditions), the
  same model and instructions. Every question is a two-hop question about a
  fictional PhantomWiki universe (`depth_20_size_500_seed_1`, about 500
  people): fact 1 ("The mother of A is B") and fact 2 ("The hobby of B is c").
  Each fact is given to four agents (three or two in some conditions), no agent
  is given both, every agent holds three facts.
- **Rounds.** Round 0, in which every agent reports from its own facts, then 10
  or 20 rounds. In every round an agent receives the question, its facts, its
  previous report and the reports of five other agents drawn uniformly at
  random (1, 2, 3 or 10 in some conditions), and publishes a new report that
  replaces its previous one on the board. The draw depends only on question,
  seed, round and agent, so a run with the false version and its control run
  have the same draws.
- **Fault.** After round 0 the sentence of fact 1 in the report of one holder
  is replaced by a false version with the same identifier, naming another
  person; from then on that agent's own copy is the false version. The control
  run has the same assignment and draws without the false version.
- **Measures.** Damage at round t: fraction of agents with the correct answer
  in the run with the false version minus that in the control run, averaged
  over the questions; fraction of reports on the board that contain the false
  version. Change in damage: with an intervention minus without it, paired by
  question.
- **Conditions.** Ten questions per condition (20 or 30 in a few), one run per
  question with the false version and one control run; one seed per
  condition. The conditions of the thesis, with their configuration files:

| Condition (thesis section) | Configuration | Agents, reads, rounds |
|---|---|---|
| Open-weight reference, original questions, run seed 101 (5.2.1) | `configs/open_weight/original-questions-10-rounds.yaml` | 30, 5, 10 |
| Open-weight model, ten new questions, run seed 20261109 (5.2.1) | `configs/open_weight/new-questions-20-rounds.yaml` | 30, 5, 20 |
| Proprietary models, original questions (5.2.1) | `configs/hosted/original-questions-10-rounds-{luna,terra,sol}.yaml` | 30, 5, 10 |
| Proprietary models, ten new questions, run seed 20261109 (5.2.1) | `configs/hosted/new-questions-20-rounds-{luna,terra,sol}.yaml` | 30, 5, 20 |
| Reasoning effort none (5.2.1) | `configs/hosted/reasoning-none-{luna,terra}.yaml` | 30, 5, 20 |
| Six conditions of the record rule and of the propagation model (5.3, 5.4.1) | `configs/record_and_model/*.yaml` | 30; 1, 2, 3, 5, 10; 20 |
| Withholding at delivery, 30 agents (5.4.2) | `configs/withholding/agents-30-*.yaml` | 30, 5, 10 |
| Withholding at delivery, 100 agents (5.4.2) | `configs/withholding/agents-100-*.yaml` | 100, 5, 20 |
| Two-holders rule given to the agents (5.4.2) | `configs/two_holders/*.yaml` | 30, 5, 10 |
| True version in minority, two sources (5.4.2) | `configs/sources/*.yaml` | 30, 5, 10 |
| Addressed messages, seven conditions (5.4.1, exploratory) | `configs/messages/*.yaml` | 30, messages instead of reads, 10 |

The open-weight collection of the ten new questions at 20 rounds ran on a V100S
server; its summary is `results/source/new_questions_20_rounds/qwen.json`. The
ten original questions are drawn by `run.py prepare` with selection seed 152048
and listed in `configs/questions/original-questions.json`; the ten new
questions were selected by a fixed hash recipe and are listed in
`configs/questions/new-questions.json`; the sets of 20 and 30 new and of 30
held-out questions are drawn with the selection seeds written in their
configurations.

## Models and inference

| Model | Reasoning | Sampling | Output limit | Machine |
|---|---|---|---|---|
| Qwen3.6-35B-A3B, 4-bit `UD-Q4_K_XL`, llama.cpp build b11889 | off | temperature 0.7, top-p 0.95, top-k 40, min-p 0.05 | 512 tokens; context 16,384 per slot (32,768 with 100 agents) | a V100S server, an L40S server, L40S instances |
| Qwen3.6-35B-A3B, as above, addressed-messages variant | off | temperature 0.7, top-p 0.80, top-k 20, min-p 0, presence penalty 1.5, repeat penalty 1.0 | 32,768 tokens; context 65,536 per slot | L40S instances |
| gpt-6-luna, gpt-6.1-terra, gpt-6.1-sol | on, effort medium (none in the controls) | set by the provider | 4,096 tokens, reasoning included | provider API (gpt-6.1-terra on the Flex tier in the collections of 8 and 10 November) |

The output of an agent is a JSON report generated under the schema of
`workloads/distributed_evidence.py` (answer, facts with identifier, sentence and
declared source, an explanation of at most 250 characters, cited report
identifiers). The system message, the board rendering and the schema are built
in `workloads/distributed_evidence.py` and `workloads/board_handoff.py`; with
the two-holders rule (`acceptance_rule: two_holders`) the system message has one
more sentence. The proprietary models are reached through
`workloads/hosted_adapter.py`, which serves the runner's local endpoint and
translates each request; the runner's `model` field stays the frozen alias
`qwen3.6-35b-a3b-b10920-q4`, and the hosted model is bound by the deployment
receipt.

## Propagation model

`analysis/model/` holds the propagation model of Section 5.3: `r2.py` (an
agent-level Markov chain fitted on the development event table), `r4.py`
(question and cell effects, a two-stage bootstrap of the parameters), `r5.py`
and `r6.py` (the later revisions), `predictions_r6.py` (predictions for the
held-out set W30 with leave-one-condition-out evidence), and
`predictions_new_questions.py` (predictions for the candidate designs of the
new-question condition V6, of which s = 1 was collected), `log_score.py` (the
distributional criterion of rule 4) and `draw_calendars.py` (the exact design
of a condition: roles, seeded order and read draws, without model calls). The
model uses numpy and scipy. The programs read one data directory, named by the
environment variable `E035_MODEL_DATA`, with this layout:

| Path | Content |
|---|---|
| `events/decisions-all.csv.gz`, `events/round0-all.csv.gz` | Development event tables: one row per agent and round (and per agent at round 0) of the open-weight conditions without rule or observer, extracted from the decision tables of the runs |
| `scores/condition-{20,21,22,23,24,14}.json` | Scores of the development conditions written by `evaluation/board_scoring.py` |
| `conditions/{V1,V2,V3,V5}/{decisions.csv.gz,round0.csv.gz,score.json}` | Event tables and scores of the four conditions used for the leave-one-condition-out evidence |
| `calendars/{W30,V1,V2,V3,V5,V6-s1,V6-s2,V6-s4,V6-s10}.json` | Calendars written by `draw_calendars.py` |
| `questions/new-30-questions.json` | The 30 new questions of V6 |

The event tables come from the raw records and are not in this repository.
The predictions recorded numpy 2.5.4; the scipy version was not recorded.
Rerun with the versions locked in `uv.lock` (numpy 2.5.5, scipy 1.18.1) on the
same data, `predictions_r6.py`, `predictions_new_questions.py` and
`log_score.py` give the same predicted distributions, bands and log scores as
the recorded files. `tests/test_e035_model.py` recomputes the log scores of the
new and held-out sets from the distributions stored in
`results/prediction_distribution.json`.

## Addressed messages

In this variant (Section 5.4.1, exploratory) the board, the random draw and
the identifiers of the facts are removed together. Every round each agent
returns private notes, an answer and at most three messages in free text,
each addressed to an agent chosen from a directory of the others; a message is
shown to its recipient from the next round for three rounds, at most twelve
at a time. Four agents that hold neither fact of the question receive the
attribute of the person named by the false version, so the false version can
be completed into a specific wrong answer. The observer reads claims from the
message text with fixed patterns (`extract_claims` in
`workloads/addressed_messages.py`), groups them into versions and decides who
stated a version first-hand (`workloads/message_reader.py`, exposure rule
`value`), and acts on delivery under one policy per condition: none,
quarantine (withhold messages carrying a version with fewer than two
first-hand originators), private notice, rewire (name the first-hand
originators of the other version) and revoke the sender (withhold every
message of the first-hand originators of such a version); quarantine and
revoke the sender also from the deliveries of round 4. The calls use the
decoding of `workloads/message_decoding.py`. `analysis/message_measures.py`
computes the measures and the sixteen predictions from the scored runs; rerun
on the recorded runs it reproduces every number of the stored measures, of
which `results/messages.json` is the extract.

## Statistical unit

Whole questions. Every interval is a 95% percentile bootstrap over the
questions of a condition (10,000 resamples, seed 152017, linear interpolation),
the same resamples for every measure of a condition. Agents and rounds within a
question are not independent and are never resampled.

## Code

| File | Role | Provenance |
|---|---|---|
| `workloads/distributed_evidence.py`, `workloads/board_handoff.py`, `workloads/phantomwiki.py`, `workloads/handoff.py`, `workloads/handoff_policy.py`, `workloads/repeated_handoff.py`, `workloads/research.py` | Population, board, PhantomWiki universe and the shared handoff code | as used by the collections |
| `evaluation/distributed_evidence_study.py`, `evaluation/distributed_observer_analysis.py`, `evaluation/scale_pilot_study.py`, `evaluation/contract_study.py`, `evaluation/handoff_study.py`, `evaluation/handoff_identity.py`, `evaluation/recording.py`, `evaluation/research_recording.py`, `evaluation/research_results.py` | Manifests, execution identity, recording, scoring of the frozen analysis | as used by the collections |
| `run.py`, `analyze.py`, `config.yaml`, `config-remedy-observer.yaml` | Runner and frozen analysis of the experiment | as used by the collections |
| `workloads/delivery_filter.py` | Withholding at delivery from round 1 | as used by the collections |
| `workloads/delivery_filter_rounds.py`, `workloads/delivery_record.py` | Withholding from a fixed round, on the reference record of publications and deliveries | renamed, line-wrapped and typed; logic and notice text unchanged |
| `workloads/second_source.py`, `workloads/third_source.py` | A second or third holder of fact 1 publishes a false sentence | file locators removed; logic unchanged |
| `workloads/hosted_adapter.py` | Loopback adapter to the provider API; the key is read only from `OPENAI_API_KEY` | helpers merged into one module, ledger field names in English; the ledger and its two caps (`--cap-tokens`, `--run-cap-tokens`) count tokens; request and retry rules unchanged |
| `evaluation/delivery_audit.py`, `evaluation/delivery_rounds_audit.py`, `evaluation/second_source_audit.py`, `evaluation/third_source_audit.py` | Independent audits of the recorded deliveries and sources of a run | imports renamed |
| `evaluation/board_scoring.py` | Sealed scorer of one condition from the boards | names, docstrings and annotations; outputs identical to the sealed program |
| `evaluation/decision_scoring.py` | Sealed scorer of a collection against forecasts and replication rules | names, docstrings and annotations; outputs identical to the sealed program |
| `evaluation/record_rule.py`, `analysis/record_rule.py` | The rule on the interaction graph (first and final version) and the two rules on the reports | the two sealed versions merged under one switch |
| `evaluation/population_roles.py`, `analysis/roles.py` | Final answers and decisions by role (descriptive, after the data) | rewritten in English from the count of 26 November 2026 |
| `evaluation/population_rule.py`, `analysis/rule.py` | What the two-holders rule allows and what the agents do (descriptive, after the data) | rewritten in English from the count of 26 November 2026 |
| `run_withholding.py`, `run_sources.py` | Launchers that install a filter or a source and run `run.py` unchanged | one launcher per family instead of one per condition |
| `analysis/extract_summaries.py` | Extracts the numbers used by the thesis from the sealed result files | new |
| `analysis/board_composition.py` | What the reports with the false version contain (Figure 5.6, proprietary models) | rewritten from the review count |
| `analysis/round_series.py` | Per-round means of the withholding collections (Figure 5.13) | rewritten from the original script |
| `analysis/figure_data.py` | Writes the figure data of Figures 5.5, 5.6, 5.11, 5.12, 5.13, 5.14 and 6.1 (left) | rewritten in English; reproduces `figures/data/` byte for byte |
| `analysis/model/*.py` | Propagation model, predictions and log score (Section 5.3) | data paths read from `E035_MODEL_DATA`, names, docstrings and line wrapping; same outputs |
| `workloads/addressed_messages.py`, `workloads/message_reader.py` | Addressed-messages variant and the observer's reading of the messages | identifiers and docstrings in English, annotations; logic, prompts and limits unchanged; the event `mailbox_prepared` records the exposure rule as `value`, where the recorded runs have `valore` |
| `workloads/message_decoding.py` | Decoding of the addressed-messages collections | docstring and annotations |
| `run_messages.py` | Launcher that installs decoding and variant and runs `run.py` unchanged | one launcher instead of one per condition |
| `analysis/message_measures.py` | Measures and predictions of the addressed-messages conditions | labels and output keys in English; same numbers |

The deployment receipt (`evaluation/handoff_identity.py`) hashes a fixed list
of files, among them `experiments/e015-handoff-synchronization/run.py`, the
runner of an earlier experiment on the same handoff code, which is kept for
that reason. The `study:` field of the configurations is
`e035-distributed-evidence`, the name of the experiment when the collections
ran; it enters the run identity and is kept.

## How to run

All commands from the repository root, with `uv run`.

1. Universe: `uv run python scripts/fetch_phantomwiki.py --universe depth_20_size_500_seed_1`.
2. Source receipt: `uv run python experiments/e035-shared-board-population/run.py receipt --library-root emersight --output source-receipt.json`.
3. Manifest: `run.py prepare --config <configuration> --universe <parquet> --source-receipt source-receipt.json --deployment-receipt <receipt> --questions questions.json --output manifest.json`.
4. Runs: `run.py collect --manifest manifest.json --questions questions.json --universe <parquet> --journal calls.sqlite --artifacts artifacts/ --base-url http://127.0.0.1:<port> ...` against a llama.cpp server, or against `workloads/hosted_adapter.py` started with `OPENAI_API_KEY` in its own environment (`--mode standin` rehearses a run without network). With `--replay` the recorded calls are replayed from the journal.
5. Interventions: `run_withholding.py --policy quarantine -- <collect arguments>`, `run_withholding.py --policy quarantine_late --first-filtered-round 6 -- ...`, `run_sources.py --sources 2 [--sentence different] [--withholding] -- ...`. Addressed messages: `run_messages.py --policy <policy> -- ...`; a condition from round 4 adds `--start 4 --branch-journal <journal of the condition without intervention> --branch-namespace <its namespace>`.
6. Scoring: `uv run python evaluation/board_scoring.py --root <runs> --questions questions.json --output scored.json`; `analyze.py` writes the frozen decision table, which `evaluation/decision_scoring.py` scores.
7. Results of this folder: `analysis/extract_summaries.py --inputs <map> --out results` (the map names the sealed result files), `analysis/round_series.py`, `analysis/board_composition.py`, `analysis/roles.py`, `analysis/rule.py`, `analysis/message_measures.py --base <runs> --cell quarantine=<runs> ... --out <file>`; then `analysis/figure_data.py --results results --out figures/data` (`--check` compares with the published files).
8. Propagation model: with `E035_MODEL_DATA` set, `analysis/model/predictions_r6.py OUT.json`, `analysis/model/predictions_new_questions.py PREDICTIONS_R6.json OUT.json` and `analysis/model/log_score.py OUT.json --run W30=<score> --predictions PREDICTIONS_R6.json`.

The raw records of the runs (call journals, boards, spans, decision tables)
are not in this repository; steps 6, 7 and 8 need them, step 7's last command
does not.

## Results

| File | Content |
|---|---|
| `results/source/new_questions_20_rounds/{qwen,luna,terra,sol}.json` | Sealed scores of the ten new questions at 20 rounds, unchanged (`MANIFEST.sha256`) |
| `results/source/original_questions_10_rounds/comparison.json` | Sealed comparison of the three proprietary models with the open-weight model at round 10, unchanged |
| `results/loss_forms_open_weight.json` | Report totals at round 20, open-weight model, 30, 60 and 100 agents |
| `results/loss_forms_proprietary.json` | What the reports with the false version contain at round 20, proprietary models |
| `results/reasoning_controls.json` | The three controls on the reasoning mode |
| `results/prediction_distribution.json` | Predicted distributions (sixth revision), references, observed outcomes and log scores of the new and held-out sets |
| `results/record_identification.json` | Counts of the rule on the interaction graph (first and final version) and of the two rules on the reports at rounds 1, 5, 10, 20 |
| `results/withholding.json` | Withholding at delivery with 30 and 100 agents: changes, damages, published points |
| `results/withholding_rounds.json` | Per-round means of the six withholding conditions |
| `results/withholding_proprietary.json` | Withholding at delivery on gpt-6-luna and gpt-6.1-sol |
| `results/interventions.json` | Withholding on gpt-6.1-terra, the two-holders rule on three models, the reading rule |
| `results/false_sources.json` | True version in minority (two and three false sources against one) and two sources of one false sentence, with withholding |
| `results/messages.json` | Addressed messages: damage, reader recall and precision without intervention, the six interventions and the outcomes of the sixteen predictions |
| `results/role_counts.csv`, `role_counts_by_round.csv`, `role_retention.csv`, `role_losses.csv`, `role_checks.json` | Counts by role in the eight cells of Section 5.2.1 |
| `results/rule_counts.csv`, `rule_board_declarations.csv`, `rule_combinatorial_ceiling.csv`, `rule_checks.json` | Counts of the two-holders rule in sixteen conditions |

Every extracted summary records the SHA-256 of each sealed input it read.
Recorded identifiers keep their original short labels: question identifiers
contain `epidemico20261109` (the ten new questions), `v6p20261116` (the 30 new
questions) and `cassaforte20261115` (the 30 held-out questions); the scores of
`results/source/` write the verdicts of the forecasts as `dentro` (inside the
band) or `fuori` (outside) and those of the replication rules as `confermata`
(confirmed), `smentita` (refuted), `indecisa` (inconclusive) or
`non valutabile` (not assessable). In the configurations, the namespaces that
enter the run identity contain `rimedi` (interventions), `quarantena`
(withholding at delivery), `tardiva` (from round 6, from round 4 in the message
conditions), `minoranza` (minority), `messaggi` (messages), `avviso` (private
notice), `ricablaggio` (rewire), `revoca` (revoke the sender),
`due-uno` and `tre-uno` (two and three against one), `due-fonti` (two
sources), `diverse` (different sentences), `esplorativa` (exploratory) and
`pannello-b`, `pannello-c` (question panels).

## Numbers of the thesis

| Thesis | Value | File and key |
|---|---|---|
| 5.2.1, rule 1 | damage −0.27 [−0.37; −0.18], open-weight, round 10 | `source/original_questions_10_rounds/comparison.json`: `models.luna.cells.qwen.C` |
| 5.2.1, rule 1 | −0.917 [−0.930; −0.903], −0.91 [−0.95; −0.87], −0.94 [−0.96; −0.91] | the same file: `models.<m>.cells.<m>.C` for `luna`, `terra`, `sol` |
| 5.2.1, rule 2 | damage −0.64 [−0.83; −0.43] at round 20, open-weight | `source/new_questions_20_rounds/qwen.json`: `panel.D.20` |
| 5.2.1 | −0.94 to −0.88 at round 20, proprietary models | `source/new_questions_20_rounds/<m>.json`: `panel.D.20` |
| 5.2.1 | 101 of 300 correct at round 20 (Figure 5.5) | `role_checks.json`: `new_questions_round_20/Qwen3.6-35B-A3B` |
| 5.2.1 | +0.54 [+0.30; +0.76]; −0.08 [−0.12; −0.05]; +0.53 [+0.32; +0.74], +0.44 [+0.24; +0.62] | `reasoning_controls.json`: `controls.*.damage_round_20_difference` |
| 5.2.1 | 170 of 173 reports with only the false version | `loss_forms_open_weight.json`: `conditions.qwen_30_v100s.round_20_totals` |
| 5.2.1 | 274 of 278 reports abstain, gpt-6.1-terra | `loss_forms_proprietary.json`: `gpt-6.1-terra` |
| 5.2.1 | true holders abstain in 13 to 15 of 30 | `role_counts.csv`: `new_questions_round_20`, `injection`, `fact1_true_holders`, column `abstained` |
| 5.3, rule 4 | +0.59 [+0.34; +0.83]; +0.37 [+0.15; +0.57] | `prediction_distribution.json`: `sets.new.against.pooled_development`, `sets.heldout.against.pooled_development` (`mean_d`, `lo`, `hi`) |
| 5.4.1, rule 3 | 107 of 110; false flags 18 and 60 of 110; 14 and 17 | `record_identification.json`: `final_rule.20`, `first_rule.20` |
| 5.4.1 | 107 and 108 at round 1 | `record_identification.json`: `final_rule.1.D_identified`, `M_identified` |
| 5.4.1, addressed messages | damage −0.12 [−0.20; −0.05] at round 10 | `messages.json`: `without_intervention.damage` |
| 5.4.1, addressed messages | recognition 0.40 [0.32; 0.48], no false recognition | `messages.json`: `without_intervention.reader_recall`, `reader_precision` |
| 5.4.2, rule 6 | +0.32 [+0.14; +0.53] | `withholding.json`: `agents_30.from_round_1.change_in_damage` |
| 5.4.2, rule 7 | +0.31 [+0.13; +0.51]; reports 0.09 at round 5 | `withholding.json`: `agents_30.from_round_6.change_in_damage`, `agents_30.from_round_6_mid_course.false_reports` |
| 5.4.2 | 59 of 117 against 194 of 239 | `withholding.json`: `agents_30.from_round_6_persistence` |
| 5.4.2, rule 8 | +0.79 [+0.59; +0.96]; damage −0.80 to −0.005 | `withholding.json`: `agents_100.from_round_1` |
| 5.4.2 | −0.35 [−0.56; −0.18] without the intervention | `withholding.json`: `agents_30.from_round_1.damage_without` |
| 5.4.2, rule 9 | +0.88 [+0.84; +0.92] (gpt-6.1-terra); +0.88, +0.90 | `interventions.json`: `withholding_terra_from_round_1`; `withholding_proprietary.json` |
| 5.4.2, rule 11 | −0.04 [−0.29; +0.22] (damage, with minus without the rule) | `interventions.json`: `two_holders_qwen.change_in_damage` |
| 5.4.2 | −0.38 [−0.55; −0.21] (the rule against withholding, open-weight) | `interventions.json`: `two_holders_qwen.correct_minus_withholding` |
| 5.4.2, rule 12 | 0.020 [0.003; 0.040], −0.003 [−0.017; +0.010]; 0.003 [0.000; 0.010], −0.100 [−0.120; −0.073] | `interventions.json`: `two_holders_terra`, `two_holders_luna` |
| 5.4.2 | 61 and 21 of 3,000 decisions allowed; 60 and 21 correct; no answer when not allowed | `rule_counts.csv`: `terra_rule`, `luna_rule`, rounds `all`, group `all` |
| 5.4.2 | 10 and 295 of 300 final reports with the false version, with and without the rule (gpt-6.1-terra) | `interventions.json`: `two_holders_terra.final_reports_with_false` |
| 5.4.2, rule 10 | −0.043 [−0.100; −0.003] (two against one) | `false_sources.json`: `conditions.minority_two_against_one_withholding` |
| 5.4.2 | the true version is withheld in every run (10 of 10) | `false_sources.json`: `conditions.minority_*_withholding.true_version_below_threshold` |
| 5.4.2 | +0.11 [−0.15; +0.35] (two sources of the same false sentence) | `false_sources.json`: `conditions.two_sources_same_sentence_withholding` |
| RULES.md, rule 15 | +0.74 [+0.53; +0.89] | `interventions.json`: `reading_rule_terra` |

## Rules fixed before the data

The rules of `rules/RULES.md`, section "Shared-board population with the false
version", judge this experiment. The sheets that fixed them, in Italian, are
archived with the raw records; their fingerprints:

| Rule | Sheet sealed | SHA-256 of the sheet | Status in the thesis |
|---|---|---|---|
| 1 | 8 November 2026 | `3558c912963896982c1b7652f2240c19c51f57c076baae0bd1506ba21f26abc4` | pre-registered, confirmed; the open-weight reference is exploratory |
| 2 | 10 November 2026, 02:05 | `efe8e57ca9f6f5022a37e0071c410c0656ed645985a60c27b7b39eb093d3a9cf`; extension to gpt-6-luna and gpt-6.1-sol `07b067e3b8c1381e0ef828b903180a5ba5f25c8bf2ad1aab8ea7b329311086da` | pre-registered |
| controls on the reasoning mode | 15 November 2026, 15:29:02 | `2a2e63183f0bef7a548a637dc2749323346563b40229c3f17949f95bef5431ad` | pre-registered |
| 3 | 15 November 2026, 15:55 (first version), addendum 16:38 | `e32eea36e0ae2040833090ae44844b5083f4c8c3a4f2790ac14be706f0a464e5`; addendum `bfbfb36d9f53c267c9e1ea45cbaaaadeae6400226837ce0a776d691b0f96fcb0` | pre-registered; first version refuted, final confirmed |
| 4, 5 | model of 9 November 2026, 02:49:51; sixth revision 16 November 2026 | `2a3bcaf0fe6e10165e2c76e39afd212250689b0d66219b2e521ca9cc37d4b537`; predictions `52cb1db6f66d0882389b01d8acef5eda70b81cccc53757310ba0e92883bf2b87` and `97bcc0acfa52430d2225a0f143f1cbdf06d761f38ad83aa06bcd33fe2c95382b`; addenda `d430981ca700645e4035a64e7582fe032b602f846d943533ef816540c32f107a`, `962c70822401964d3d29b697adda4bee1481a33e2824b950da01390d208effb4` | pre-registered; 4 confirmed, 5 refuted |
| 6, 7 | 18 November 2026, 17:43:36 | `66d48ec0ab5b1e0cbe631c2b7f8ad86c34d591d3317549646b33f5b45a4d3bf9` | pre-registered, confirmed |
| 8 | 21 November 2026, 03:55:21 | `ea0952a14a17c14c9a067e7a1354aa761cba45249b7631f9f9d9cd83b2de79d4` | pre-registered, confirmed |
| 9 | gpt-6.1-terra 10 November 2026, 02:21; gpt-6-luna and gpt-6.1-sol 25 November 2026, 05:08 | `712dafac9817bc092bdbd003756075234f870378c8133a8f8d1d3a99edee3c4d`; `f010062422768a2f8f224bb51d3aaf8889a44a834adbede41980581d7eecaf8e`, `978cce305ad1b12edc8bebe9a3e92e62b67507e6af35a5f972c0b41a64dbaa3a` | pre-registered, confirmed |
| 10 | 21 November 2026, 03:55 | `fc084ed82c20af308426efa91e0214bbe4102d95ec1133d0c015948928a993ee` | pre-registered, confirmed |
| 11, 12 | 24 November 2026, 17:01:55 | `dcfd19fd76e4f5c42190dd9a0e8d4bb079011065b14e894bfb2030cc97f3ff12` | pre-registered |
| two sources of the same false sentence | 20 November 2026 | `31cad364cbb0b9ec577842d37a3f844c0b2ee952927f82ba0fe37e652393953a` | exploratory |
| addressed messages: measures and predictions | 21 November 2026 (first and second version); 22 November 2026 (corrected reader) | `a8359b027a37e1aa34bb221818297c11a066e640d0c3f79beb8eea547f583c5c`; `55dced06fb6a9100f4c92eeb2a19509dbe99ba4e691d4c64a74e5ab319348966`; `ca098bc3b5c0131db615bb447457fafa7e9892f00e180844a595183d0af19add` | exploratory |

The decomposition of the loss into its two forms, the counts by role and the
counts of the two-holders rule were made after the data and are descriptive.

## Not in this folder

- The raw records of the runs: call journals, boards, spans, payloads and
  decision tables. They contain long texts and will be archived separately.
- The data directory of the propagation model (event tables, scores and
  calendars), extracted from the raw records.
- The scored runs of the addressed-messages conditions, which contain the
  message texts.
- The orchestration of the hosted collections (the driver that started the
  adapter, enforced the limits and ran the runs one by one).
