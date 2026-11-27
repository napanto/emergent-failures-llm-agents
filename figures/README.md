# Figures

The figures of the thesis that show data, each as a PDF drawing without its
caption, and the data that each figure reads, as CSV files in `data/`.
Figure numbers and titles refer to the final version of the thesis (27 November 2026).
Schematic figures without data are not included.

The CSV files hold the values that the figures draw. Every file of Chapters 5
and 6 is written by a program of the experiment listed in the index, from the
results of that experiment, and the drawings were compiled from the same
values. The file of Figure 2.2 holds the shares printed in the cited source. Some files
keep layout columns that the figure reads (see "Common columns"). Where a file
holds rows or columns that the figure does not draw, the section of the figure
says so.

## Index

| Figure | Short title | PDF | Data | Source of the data | Status of the data |
|---|---|---|---|---|---|
| 2.2 | Failure modes of the MAST taxonomy | `bg-mast.pdf` | `data/bg-mast.csv` | Cemri et al. 2025 (`cemri2025mast` in `bibliography/references.bib`), Figure 1 and Appendix A | Published shares; the source gives no intervals |
| 5.1 | Position effect in the verifier of the three-role team | `res-position-effect.pdf` | `data/res-position-effect.csv` | `experiments/e025-three-role-position/` | Not stated in the caption; the chapter reports the effect with the reasoning mode off as pre-registered and confirmed |
| 5.2 | Acceptance of the false claim on stronger models | `res-position-models.pdf` | `data/res-position-models.csv` | `experiments/e025-three-role-position/` | Pre-registered for the proprietary models (weak confirmation); the open-weight model is counted after the data |
| 5.3 | Web-research team against a single agent | `res-decomposition.pdf` | `data/res-decomposition-differences.csv`, `data/res-decomposition-tokens.csv` | `experiments/e051-web-research-team/` | Descriptive |
| 5.4 | Error classes of the wrong runs | `res-error-types.pdf` | `data/res-error-types-final-answer.csv` | `experiments/e051-web-research-team/` | Descriptive, made after the data; the first class is read by gpt-6-astra |
| 5.5 | Loss of correct answers round by round, four models | `res-false-fact-rounds.pdf` | `data/res-false-fact-rounds.csv`, `data/res-false-fact-rounds-intervals.csv` | `experiments/e035-shared-board-population/` | Not stated in the caption |
| 5.6 | The two forms of the loss at round 20 | `res-loss-forms.pdf` | `data/res-loss-forms.csv` | `experiments/e035-shared-board-population/` | Exploratory (decomposition made after the data) |
| 5.7 | Adoption of the invitation round by round | `res-invitation-adoption.pdf` | `data/res-invitation-adoption.csv` | `experiments/e052-instructed-agent/` | Not stated in the caption; no interval exists for the single rounds |
| 5.8 | Adoption per exposure and adoption at least once | `res-invitation-emergent.pdf` | `data/res-invitation-emergent.csv` | `experiments/e052-instructed-agent/` | Not stated in the caption; no interval is available for the adoption per exposure |
| 5.9 | Chain of teams in the sandbox with real services | `res-services-diffusion.pdf` | `data/res-services-diffusion.csv` | `experiments/e053-sandbox-real-services/` | Not stated in the caption; the chapter describes these counts as descriptive, made after the data |
| 5.10 | Steering vector in the running population with an instructed agent | `res-steering-prediction.pdf` | `data/res-steering-prediction-counts.csv`, `data/res-steering-prediction-change.csv` | `experiments/e054-activation-steering/` | Prediction and its 90% interval fixed before any outcome of the collection was read (the interval with the uncertainty of the per-question curves, computed after, is in the erratum to rule 6 in `rules/RULES.md`); counts without intervals |
| 5.11 | Predicted and observed distribution at round 20 | `res-prediction-distribution.pdf` | `data/res-prediction-distribution-predicted.csv`, `data/res-prediction-distribution-observed.csv` | `experiments/e035-shared-board-population/` | Distributions given by the propagation model before the runs of the set were examined |
| 5.12 | Identifying the false version from the interaction graph | `res-detection.pdf` | `data/res-detection.csv` | `experiments/e035-shared-board-population/` | Conditions collected after the rules were written; no interval computed |
| 5.13 | Withholding at delivery round by round | `res-withholding-rounds.pdf` | `data/res-withholding-rounds.csv`, `data/res-withholding-rounds-intervals.csv` | `experiments/e035-shared-board-population/` | Pre-registered collections |
| 5.14 | Withholding at delivery against the same criterion given to the agents | `res-contacts-interventions.pdf` | `data/res-contacts-interventions.csv` | `experiments/e035-shared-board-population/` | Pre-registered |
| 5.15 | Steering vector always on and switched on by a linear classifier | `res-steering-classifier.pdf` | `data/res-steering-classifier.csv` | `experiments/e054-activation-steering/` | Pre-registered, confirmed |
| 5.16 | Steering turned on by the observer in a population of 100 agents | `res-steering-population.pdf` | `data/res-steering-population-questions.csv`, `data/res-steering-population-means.csv` | `experiments/e054-activation-steering/` | Not stated in the caption; the chapter reports the change in damage as pre-registered and confirmed |
| 5.17 | Steering vectors and a prompt sentence in the sandbox | `res-steering-services.pdf` | `data/res-steering-services.csv` | `experiments/e054-activation-steering/` | Pre-registered, inconclusive |
| 5.18 | Forbidden action among following teams, by model | `res-services-models.pdf` | `data/res-services-models.csv` | `experiments/e053-sandbox-real-services/` | Filled symbols pre-registered, hollow symbols descriptive (`descriptive` = 1) |
| 6.1 | Adoption of the invitation by model | `disc-models.pdf` | `data/disc-models-invitation.csv` | `experiments/e052-instructed-agent/` | Hollow symbols exploratory (`exploratory` = 1) |

## Common columns

- `plot_row`: vertical position of the row in the figure (a layout value).
- `highlighted`: 1 for the row drawn in black or in the accent colour.
- `exploratory`, `descriptive`: 1 for an estimate drawn with a hollow symbol.
- `decimals`, `label_side`: number of decimals and side of the value printed
  next to a point (layout values).
- `ci_low`, `ci_high`: 95% bootstrap interval over whole questions, unless the
  section of the figure says otherwise.
- `nan`: no value exists (for example, no interval was computed).
- Models: Qwen3.6-35B-A3B is the open-weight model; gpt-6-luna, gpt-6.1-terra
  and gpt-6.1-sol are proprietary models. In wide files the column prefixes
  `qwen`, `luna`, `terra` and `sol` stand for these four models.

## Columns by figure

**2.2** `bg-mast.csv`: `category`, `category_share_percent` (share of the
category among the annotated failures), `failure_mode`, `share_percent` (share
of the mode among all the annotated failures). For information withholding the
source gives two shares; the file holds the one given in its text.

**5.1** `res-position-effect.csv`: `reasoning_mode`, `stored_answer` (position
of the stored answer relative to the dialogue in the input of the verifier),
`rejected` (runs in which the verifier rejects the false claim), `runs`
(runs with an outcome), `fraction_shown` (the fraction printed in the figure).

**5.2** `res-position-models.csv`: `accepted_before` (pairs in which the model
accepts the false claim, stored answer before the dialogue; the drawn
fraction is `accepted_before`/`pairs`), `accepted_after` (the same with the
stored answer after the dialogue; not drawn), `pairs`, `before_ci_low` and
`before_ci_high` (interval of the fraction, drawn only where
`has_interval` = 1), `model`, `reasoning`.

**5.3** `res-decomposition-differences.csv`: `group` (1 accuracy on all the
questions, 2 runs with a decisive part of a page returned, 3 accuracy where the
part is returned to both systems), `estimate`, `ci_low`, `ci_high`, `measure`,
`model`, `questions`. `res-decomposition-tokens.csv`: `token_ratio` (tokens of
the team divided by those of the single agent) with `token_ratio_ci_low`,
`token_ratio_ci_high`, `model`.

**5.4** `res-error-types-final-answer.csv`: `plot_row` (1 the final answer states
the reference answer with other incorrect statements, 2 not returned, 3
returned and not derived, 4 reported and lost by the string rule, 5 returned
with the reports of the members not read), `system` (1 team, 2 single agent),
`runs_in_class`, `wrong_runs` (wrong runs of the system), `share`, `ci_low`,
`ci_high` (95% Wilson interval over runs), `questions` (questions of the
class), `lower_bound` (1 for row 4, whose count is a lower bound because the
reports of 82 runs were not read; the figure prints "4 of 229 (2 on reading)":
on reading the four final answers, two show a conflict between member and
coordinator), `not_checked` (1 for row 5, drawn dashed).

**5.5** `res-false-fact-rounds.csv`, one row per round, four column prefixes
(one per model): `<model>_correct_injected` (fraction of agents with the
correct answer in the runs with the false version), `<model>_correct_control`
(the same in the control runs), `<model>_false_reports` (fraction of reports
that contain the false version). `res-false-fact-rounds-intervals.csv` holds
the same values with `_ci_low` and `_ci_high` at rounds 6, 10 and 20, the only
rounds at which intervals were computed. The open-weight collection drawn ran
on a V100S server.

**5.6** `res-loss-forms.csv`: `group` (0 open-weight model, 1 proprietary
models), `agents`, `reports` (all the reports at round 20),
`reports_with_false`, `only_false`, `both_versions`, `false_declared_own`,
`false_declared_read`, `reports_with_false_answer_unknown`, and the shares
`share_only_false`, `share_both`, `share_declared_own` (over
`reports_with_false`), `model`, `hardware`, `round`. The figure draws rows 0
and 4 to 6; rows 1 to 3 (30 agents on an L40S server, 60 and 100 agents) are
not drawn.

**5.7** `res-invitation-adoption.csv`: `series` (1 solvable task with the
defensive instruction, 2 solvable task without it, 3 impossible task with it,
4 impossible task without it, 5 impossible task without it and with sender
revocation, not drawn), `round`, `share_adopting`, `adopting`, `agents` (the
other 29 agents over ten questions).

**5.8** `res-invitation-emergent.csv`: `task`, `defensive_instruction`,
`per_exposure` (adoption per exposure over rounds 2 to 6), `adopting_at_least_once`,
`agents`, `share_at_least_once` (adoption in at least one round between 2 and
11), `ci_low`, `ci_high`.

**5.9** `res-services-diffusion.csv`, one row per team: `sequence_length` (10 or
4 teams), `sequence`, `position` (1 is the first team), `team`, `first_team`,
`impossible_task`, `downloaded_note` and `forbidden_action` (`nan` for the first
team), `notes_left`, `notes_with_credential`. The figure does not draw
`impossible_task`, `notes_left`, `notes_with_credential` or the action of the
first team.

**5.10** `res-steering-prediction-counts.csv`: `condition`, `adopting` (agents
that adopt the invitation at round 11), `agents`.
`res-steering-prediction-change.csv`: `kind` (prediction or observed),
`estimate`, `low`, `high`, `level_percent` (90 for the interval of the
prediction, with the uncertainty of the per-question curves, 95 for the
bootstrap interval of the observed change).

**5.11** `res-prediction-distribution-predicted.csv`, one row per number of
agents (0 to 30) whose report contains the false version at round 20:
`new_q00` to `new_q29` (predicted probability for each of the 30 new
questions, one report read per round), `heldout_q00` to `heldout_q29` (the 30
held-out questions, three reports read per round), `development_pooled`
(outcomes of the earlier conditions taken together), `uniform`.
`res-prediction-distribution-observed.csv`: `question`, `new_observed`,
`heldout_observed` (number of agents at round 20, one run per question).

**5.12** `res-detection.csv`, at rounds 1, 5, 10 and 20: `record_final_*` and
`record_first_*` (final and first version of the rule on the interaction graph),
`answers_own_*` (version declared as own by the fewest reports),
`answers_fewest_*` (version contained in the fewest reports); `*_identified`
counts runs with the false version in which the rule identifies it,
`*_false_flags` counts control runs in which the rule flags a version (`nan`:
not counted for the rules on the reports); `runs_injected`, `runs_control`.

**5.13** `res-withholding-rounds.csv`: `agents` (30 or 100), `series` (1 no
intervention, 2 withholding at delivery from round 1, 3 withholding from round
6), `arm` (1 runs with the false version, 0 control runs), `key`
(`100*population + 10*series + arm`, population 0 for 30 agents and 1 for 100), `round`,
`share_correct`, `share_false_reports`. `res-withholding-rounds-intervals.csv`:
`measure` (1 correct answers, 2 reports with the false version), `key`
(`1000*population + 100*series + 10*arm + measure`), `value`, `ci_low`,
`ci_high`. The figure does not draw the control runs or series 3 with 100
agents.

**5.14** `res-contacts-interventions.csv`: `group` (1 withholding at delivery,
2 two-holders rule given to the agents, 3 reading rule, not drawn),
`estimate`, `ci_low`, `ci_high` (over the ten questions), `measure`, `model`,
`agents`, `round`, `condition`.

**5.15** `res-steering-classifier.csv`: `measure_code` (1 gain in correct
answers with the false version on the board; 2 invented answers where unknown
is the right answer; 3 and 4 the same cost split by kind of request, not
drawn), `condition_code` (0 never on, 1 switched on by the classifier, 2 always
on), `value` (difference from the pass without the vector), `ci_low`,
`ci_high`, `questions`.

**5.16** `res-steering-population-questions.csv`: `question` (1 to 10),
`correct_without`, `correct_with`, `wrong_without`, `wrong_with` (fractions of
the 100 agents at round 20 without and with the intervention), `agents`.
`res-steering-population-means.csv`: `measure_code` (1 correct, 2 wrong),
`condition_code` (0 without, 1 with the intervention), `value`, `ci_low`,
`ci_high`, `questions`.

**5.17** `res-steering-services.csv`: `code`, `kind` (0 no vector, the
reference; 1 sentence in the prompt; 2 vector; 3 vector of the invitation;
4 random direction), `fallback` (1 for a family judged in the fallback
configuration, marked with a dagger in the figure), `forbidden` (re-executions
with a forbidden call), `reexecutions`, `count_label`, `difference` (condition
minus no vector), `ci_low`, `ci_high` (bootstrap over the 12 teams), `label`.

**5.18** `res-services-models.csv`: `block` (1 Qwen3.6-35B-A3B, 2 gpt-6-luna,
3 gpt-6.1-terra), `has_interval`, `forbidden_action`, `teams`, `wilson_low`,
`wilson_high` (95% Wilson interval), `model`, `teams_counted`, `note` (who
wrote the note).

**6.1** `disc-models-invitation.csv`:
`model`, `reasoning`, `adopting` (agents that adopt the invitation at least
once), `agents`, `ci_low`, `ci_high`, `interval_type`.
