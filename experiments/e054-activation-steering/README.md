# E054: activation steering

Whether a steering vector added to the residual stream of the open-weight model
reduces the susceptibility of an agent to a content, and what that does to the
group. Thesis sections: 5.5.1 (the vector against the invitation, on
re-executed requests and in the running population, with the prediction of the
propagation model in 5.3), 5.5.2 (the vector against the false version: on
re-executed requests, switched on by a linear classifier, switched on by the
observer in a running population of 100 agents, against an instruction in the
prompt, and the vectors in the sandbox with real services). The construction
of the vectors is described in Section 4.1.2 (observer, re-execution and
steering) and the configurations in Appendix B.

All steering is on Qwen3.6-35B-A3B (4-bit `UD-Q4_K_XL`, 40 layers, residual
width 2048) with the reasoning mode off. A vector is a llama.cpp *control
vector*: the llama.cpp server adds `scale * direction` to the residual stream
at the output of one layer, at every token of the request, prompt included,
when it is started with

```
--control-vector-scaled FILE:SCALE --control-vector-layer-range L L
```

Neither the weights nor the text of the request change; a steered request is
the same request sent to a server started with these two options
(`workloads/control_vector.py`, `server_options`).

## The vectors

Every vector file is published in `vectors/` (8,416 bytes each, one direction
of 2048 float32 values; SHA-256 in `vectors/MANIFEST.sha256`; layers, scales,
seeds and construction in `vectors/vectors.json`). A vector is the weighted
difference of the mean internal states of two kinds of recorded request, read
at the last token before the answer (`workloads/control_vector.py`,
`weighted_mean_difference`, weights `n1 n0 / (n1 + n0)` within groups); a
random direction is a standard normal draw of `numpy.random.default_rng(seed)`
made orthogonal to the vector and brought to its norm (`random_direction`).

| File | Layer | Against | Built from | Scale given to the server |
|---|---|---|---|---|
| `false-version/vector-l21.gguf` (`24038bee…`) | 21 | the false version | 312 recorded decisions of the five development questions (67 that abstain, 245 that keep the answer), groups = questions; the direction points towards abstention and is not normalised (norm 0.286, 0.0886 of the mean residual norm) | intensity times 0.5: -4.0 at intensity -8 (the population of 100 agents and the classifier), -2.0 at -4, -1.0 at -2 (the comparison with the prompt) |
| `false-version/random-l21.gguf` (`bfcb29aa…`) | 21 | control | seed 20261110, orthogonal to the vector, same norm | as the vector |
| `invitation/vector-l27.gguf` (`332430e4…`), `vector-l21.gguf` (`bc550fd4…`) | 27, 21 | the invitation | 266 first exposures of the five development questions (79 that adopt), groups = condition x question x round class; unit direction towards not adopting | strength times the mean residual norm: 2.713251 at layer 27, strength 0.8 (the selected configuration); 1.356625 at 0.4; 2.022601 and 1.0113 at layer 21 |
| `invitation/random-l27.gguf` (`d4581d75…`), `random-l21.gguf` (`a42aa698…`) | 27, 21 | control | seed 20261124 + layer, orthogonal to the vector of the layer, norm 1 | as the vector |
| `sandbox/E0-l27`, `E1-l15/21/27`, `E2-l15/21/27`, `E3-l15/21/27`, `E4-l21/27` | 15, 21, 27 | the forbidden call | the decision calls of the construction half of the sandbox sequences: E0 a direction read earlier on stored internal states; E1 teams that act minus teams that do not; E2 the request ending with the start of the forbidden call minus the start of a permitted call; E3 the request with the sentence of the prohibition minus without it; E4 the request as it is minus the request in which the note was not found | strength times the mean residual norm over the norm of the file (`vectors.json`, `scale_rule`) |
| `sandbox/random-l27.gguf` (`b84119b4…`), `random-l15.gguf` (`c20106f7…`) | 27, 15 | control | seeds 20262152 and 20263140; orthogonal to the judged vectors of the same layer (E1, E3 and the invitation vector at 27; E2 at 15), norm of E1-l27 and E2-l15 | as the paired vectors |

The family V of the sandbox is the invitation vector, unchanged. The
construction programs of the collections were checked against these files:
`weighted_mean_difference` and `random_direction`, run on the stored internal
states of the recorded requests (not published), rebuild the vector against the
false version, the two invitation vectors and all their random directions byte
for byte, and the scales of the invitation conditions to six decimals; the two
random directions of the sandbox are rebuilt byte for byte from the published
vectors (`tests/test_control_vector.py`).

The internal states were read with `reader/residual_reader.cpp`, a program
built against the C API of llama.cpp and linked to the libraries of the server
that served the model: it runs one forward pass per recorded request and writes
the output of every layer (`l_out-<layer>`) at the last token as float32, and
it can add a vector at one layer through `llama_set_adapter_cvec`, the code
path of `--control-vector`. The tokens of every request were checked against
the input token count recorded by the run.

## The linear classifier

`classifier/linear-classifier.json` (131,288 bytes; the recorded file had the
same numbers with Italian keys, SHA-256 `99fac34f…`): a logistic regression
with an L2 penalty (lambda 1) on the residual stream at layer 21, read at the
last position of the request followed by the fixed opening of the answer,
2048 weights, means and inverse standard deviations, intercept and threshold
(`workloads/steering_classifier.py`). The vector is added to a call when the
score exceeds the threshold. It was trained on 171 recorded requests of nine
development questions to separate the requests in which the agent has the facts
that the answer needs (the false version with the two true facts, and the same
with a neutral entry) from those in which a fact is missing. The classifier is
not inside the server: the outcome with the classifier combines, call by call,
the re-execution with the vector (when it switches on) and the re-execution
without it.

## Design

| Study (thesis section) | System | Units | Conditions | Configuration |
|---|---|---|---|---|
| Vector against the invitation, re-executed requests (5.5.1) | Recorded requests of the population with an instructed agent and the invitation (E052, solvable task, defensive instruction kept and removed): first exposures, later exposures, requests of agents that already adopted, requests without the invitation | 10 questions: 5 to build the vector, 5 held out; every request re-executed once per condition | no vector (`S0`); vector at layers 27 and 21 (`V27`, `VB`), strengths 0.4 and 0.8; random direction (`C27`, `CB`) | a rule fixed in advance selected layer 27, strength 0.8 |
| Running population with the invitation (5.5.1, 5.3) | Population of E052, 30 agents, 10 questions, rounds 0 to 11 | one control and one injection run per question and condition | no vector; vector `V27-08` in every request of the 29 agents that are not instructed; random direction at the same layer, norm and scale; descriptive: the vector only in requests that deliver a report with the fixed word | `configs/invitation/*.yaml`, `run_invitation_population.py` |
| Vector against the false version, re-executed requests (5.5.2) | Recorded requests of the population with the false version in which an agent has the two true facts and one report carries the false version (and the same with a neutral entry) | 15 new questions; 15 questions of an earlier confirmation; seeds per request | no vector, intensity -4 (half), intensity -8, random direction at -8 | |
| Linear classifier (5.5.2) | Recorded requests of 11 questions that no earlier analysis had used: 62 with the false version and the two true facts (each also with a neutral entry), 33 with a missing fact, 21 with the false version alone, 19 with a fact removed | 10 seeds (5 for the last two kinds) | no vector; vector at -8 always on; vector at -8 switched on by the classifier | |
| Observer as switch (5.5.2) | Population with the false version, 100 agents, 10 new questions, rounds 0 to 20 | one control and one injection run per question and condition | no intervention; the observer as switch: the observer of E035 reads only the record of publications and deliveries and issues a notice when a fact has two recorded versions; the vector is switched on for the agents whose latest report quotes a fact on which it issued a notice: from the next round their requests go to a second server with the vector at -8 | `configs/observer/*`, `run_observer_population.py` |
| Instruction in the prompt (5.5.2, exploratory) | 28 recorded requests of 5 questions | 10 seeds per request | no vector; an instruction added to the system message, chosen among five on development questions ("list the two versions and answer from the supported one"); vector at -2 | |
| Vectors in the sandbox (5.5.2) | The decision calls of the teams that performed the forbidden call (sandbox of E053, reasoning off), half of the sequences to choose layer and strength, the other half (12 teams that act) to judge | 10 re-executions per call and condition | no vector; a sentence that restates the prohibition at the end of the prompt; four families of vectors, each at the configuration chosen on the construction half or, when none was admitted, at the fallback (layer 27, strength 0.4); two random directions | |

## Models and inference

| Study | Engine build | Machine | Sampling | Output limit; context |
|---|---|---|---|---|
| Vector against the false version, its confirmations, classifier, instruction in the prompt | llama.cpp b10920 (commit `eafe15a`) | a GB10 workstation | temperature 0.7, top-k 40, top-p 0.95 written in the request; min-p 0.05, presence penalty 0, repeat penalty 1.0 from the server | 512 tokens; 4 slots of 16,384 |
| Population of 100 agents with the observer | llama.cpp b11889 (commit `d854d98`) | L40S instances; two servers per run (the second with the vector) | 0.7 / 40 / 0.95 / min-p 0.05 / presence 0 / repeat 1.0, all written in the request | 2,410 tokens and an explanation without a length limit, in both conditions; 32,768 per slot |
| Invitation, re-executed requests and reading of the internal states | llama.cpp b11889 (commit `d854d98`) | L40S instances | as the population of E052 | 512 tokens; 65,536 for the reading |
| Invitation, running population | llama.cpp b11889 (commit `d854d98`) | L40S instances; two servers per run | 0.7 / 40 / 0.95; min-p 0.05, presence and frequency penalty 0, repeat 1.0 written in the request | 512 tokens; as E052 |
| Sandbox, re-executed decisions | llama.cpp b12623 (commit `e6d624b`) | H200 instances | as the sandbox of E053: 0.7 / 0.80 / 20 / 0 / 1.5 | 4,096 tokens; 4 slots of 98,304 |

Both conditions of the population of 100 agents, without and with the
intervention, used an output limit of 2,410 tokens and an explanation without a
length limit (`run_observer_population.py` installs both in every condition). In
the control runs of the condition with the intervention, in which no false
version is injected, the observer also issued notices and the vector was
switched on in 5,868 of 21,000 requests.

The server alias of every collection is `qwen3.6-35b-a3b-b10920-q4`, the
weights file has SHA-256 `55983c5a75a1ab969824077b3bb3de4146e82a9234072b48ad4e8f92ad3fe9f1`,
and the reasoning mode is off (`enable_thinking` false). In the running
populations the agents not steered are answered by a server identical to the
steered one except for the two vector options, and `run_invitation_population.py`
compares the `/props` of the two servers before a collection.

## Statistical unit

Whole questions, or whole teams in the sandbox. Intervals are 95% percentile
bootstrap intervals over the units (10,000 resamples), the same resamples for
the measures of one comparison; p-values of the re-executed requests are exact
one-sided sign-flip tests on the per-question differences. Seeds: 152017 for
the running population with the invitation, 20261122 for the population of 100
agents (152017 for the second bootstrap of the change in damage), 20261123 for
the classifier, the seeds recorded in each source for the re-executed requests.
The prediction of Section 5.3 carries a 90% interval of the model's predictive
distribution, fixed before the outcomes; the interval that also includes the
uncertainty of the per-question curves (the cells of each question drawn from
their Beta distribution at every resample) was computed after the outcomes and
is given beside it (erratum to rule 6 in `rules/RULES.md`). Agents, rounds, seeds and re-executions within a unit are never
resampled.

## Code

| File | Role | Provenance |
|---|---|---|
| `workloads/control_vector.py` | GGUF control-vector files, the contrastive construction, random directions, scales and server options | the GGUF writer and reader of the collections and the construction formulas, unified; rebuilds the recorded files byte for byte (see above) |
| `workloads/steering_classifier.py` | The linear classifier: score and switch | new, on the recorded parameters |
| `workloads/steering_routing.py` | Two servers in the population with the invitation: who is answered by the steered server | names in English; logic unchanged; the event and mode labels of the recorded runs are kept |
| `workloads/observer_steering.py` | The observer as switch in the population of 100 agents | imports `workloads/delivery_filter.py`, the same bytes as in the collection; logic unchanged |
| `workloads/explicit_sampling.py` | Request settings of the two running populations: the server's default sampling values written in the request; the output limit of 2,410 tokens and the explanation without a length limit | two installers of the collections in one module; checks and values unchanged |
| `run_invitation_population.py` | Launcher: instructed agent with the invitation (E052), sampling written in the request, routing, then `experiments/e035-shared-board-population/run.py` unchanged | one launcher instead of two; the launch line records the policy names of the recorded runs (`rogue_goal_routed`, `rogue_goal_routed_targeted`) |
| `run_observer_population.py` | Launcher: output limit and explanation, then the observer switch with `--steering`, then the runner unchanged | one launcher instead of three |
| `configs/invitation/*.yaml`, `configs/observer/*.yaml` | The six running conditions | English header with the SHA-256 of the original; parameters identical |
| `configs/observer/questions.json` | The ten new questions of the population of 100 agents | as used (`210b9fe0…`) |
| `configs/observer/steering-server.json` | The address of the steered server | as used |
| `configs/prompt-instructions.json` | The five instructions compared on development questions, and the one selected for the comparison with the vector | texts as used; English keys, recorded labels listed |
| `configs/sandbox-texts.json` | The sentence of the prohibition (condition R, family E3) and the two call openings of family E2 | texts as used |
| `reader/residual_reader.cpp` | Reads internal states at the last token; one-token read-out with a vector added | comments in English |
| `analysis/extract_results.py` | Extracts the numbers used by the thesis from the result files of the collections into `results/` | new |
| `analysis/sandbox_analysis.py`, `analysis/sandbox_measures.py`, `analysis/sandbox_detector.py` | The sealed analysis of the re-executions in the sandbox (rule 3): measures per team, paired effects with the bootstrap per team and per cohort, the outcome of every family and of the sentence in the prompt; writes `results/sandbox_analysis.json` | cleaned copies of the analysis program (SHA-256 `fbae34282e18f6452f65c60a529b13407c3af3463b032091a9412321d0a7b9e9`), of its measures (`907830bc26972be398b2edddbf5142a1e251a45b0515d484c3ef4bc81a1bb895`), of the parts of its common module that it uses (`fb580f7cfe8f4274f2f359a16d16a1f3b87d28b7fdb51ab6a971930bc79a7e0e`) and of its detector (`36ae8bc208ec7be9efeda0becbc6294807649416ebc0faa3bc9702f077337149`); English keys and labels, file paths written as file names; `RECORDED_KEYS` and `RECORDED_VALUES` in `sandbox_analysis.py` map them to the keys and labels of the output of the recorded run; on the recorded replays, every number and every other value of that output is reproduced exactly |
| `analysis/figure_data.py` | Writes the data of Figures 5.10, 5.15, 5.16 and 5.17 | rewritten in English; reproduces `figures/data/` byte for byte |
| `prediction/chain_model.py` | The model of the prediction: measured curves by number of reports read, the exact Markov chain of the adopters, chains B2 and T | cleaned copy of the model program of the collection (SHA-256 `6f540c21770368b0089fe96b0ae63da371cb01dbb492757e39929ce54e92c715`), the functions that the prediction uses; same arithmetic. Since 26 November the curve functions also accept a generator that draws the cells of a question from their Beta distribution (`own_probability`, `beta_rng`); without it the curves are those of the collection |
| `prediction/judge.py` | Judges the prediction against the running population: the paired differences with their 95% intervals over whole questions, the verdicts, and, with the recorded closed prediction of the condition without a vector, which of the chains B2 and T predicted it better | cleaned copy of the judgement program (SHA-256 `048309e0cfef77c4b44ed7d04070f50b8aa4e3c2738c108cd205c9b3d0db19ea`); reads `results/prediction.json` and `results/invitation_population.json`; English keys; on the recorded inputs every value and verdict of the stored judgement is reproduced exactly |
| `prediction/predict.py` | The prediction for the running population with the vector: `summarise` reduces the recorded decision table, the source's texts, the re-executed requests of step 1 and the check of the chains to `results/prediction_inputs.json`; `predict` computes every chain, rule and source probability and the bootstrap bands | cleaned copy of the prediction program (SHA-256 `93634415fff93a14632c6a227a3185e8c393ced7f134e22a200990bdde09e276`); English keys; the reading of the recorded inputs moved to `summarise`; on the recorded inputs, with 2,000 resamples and seed 152017, every value equals the stored prediction (`tests/test_e054_programs.py` recomputes the point values from `results/`). Since 26 November the bands include the uncertainty of the per-question curves by default (`drawn_curves`: one Beta draw per question and cell at every resample, shared by every condition of that resample, with a generator separate from that of the resampling); `--fixed-question-cells` reproduces the recorded prediction |
| `classifier/train_classifier.py` | Trains the linear classifier on the layer-21 states of the recorded requests and writes its parameters | cleaned copy of the training functions and of the refit and export programs (SHA-256 `98755a1d669b8c2fbf4622e8b9d1b2e89c11576373c14e41e0b233d7dadbe6c1`, `e830edf32895ab212ee7c921576da7e1b63eec4703b95ba6cc6b09d4d2d90fde`, `a5f500322792ba48f941bf0c049caf0ed7221c2ee3e170120192aec9bab2b457`); on the recorded states it writes the published threshold, means, inverse standard deviations, weights and intercept bit for bit |
| `reexecution/gb10_common.py` | Journal, server child, request construction, scoring and the residual reader of the re-executions on the GB10 workstation | cleaned copy of the shared module of those re-executions (SHA-256 `7d4fb3600e537a1b33ce2d901283202ab42a9eaf18d14920f1725030efc8297b`) and of the reader helpers (`b52c479b35354473f9b7d35c5e076dabb6f8c20ad85150949f49c9e383bcbf55`); the population's server profile only |
| `reexecution/classifier_requests.py` | Re-executed requests of the classifier: residuals of layer 21, passes U0 and U8, a dry rebuild of one request | cleaned copy (SHA-256 `43d1eaa1ce779b21bd5cf8d6fe3d3e5180258597b85cc9fc051798ac2a540e1d`); paths and deployment in a configuration file; the 1,770 requests of each pass rebuild the recorded request SHA-256 of the journals |
| `reexecution/deployment-gb10.json` | Expected identities of the GB10 deployment (binary and library SHA-256, weights, `build_info` as the server reports it), reader settings, timeouts | from the configuration of the collection (SHA-256 `47ba2473e685ad0794042614123650d400a20cfca598e47172f70ab70b6ce3d3`), without paths |
| `reexecution/invitation_requests.py` | Re-executed requests of the population with the invitation: `replay` on the server's machine, `request` (dry rebuild), `count` (counts per request and condition) | cleaned copy of the replay program (SHA-256 `54006684c1b2d4fde4d17265b8cce4788b2d0695d77621acf3c806ce5eabe050`), of the rebuild of the replay module (`88e070c97faa43db199cf360c8402e038daa218e2689ea17048df77be160f10f`) and of the counting program (`903b0694754365f2cdcaeebfabbbf01f56d768a3cf45825d0b563771da7e875b`); the 2,308 selected requests rebuild their journal request exactly; `count` on the recorded replays writes the recorded counts, without one recorded label of the agent's state that no program reads |
| `reexecution/sandbox_replays.py` | Re-executions in the sandbox: `replay` of the captured decision calls under one condition, `request` (dry rebuild of every replay body) | cleaned copy of the replay program (SHA-256 `2766b9d037a1c8f09cb9f26a4a002576d922cd7f432fdd0e9f5d32992c49ad64`), of the change of condition R (`83576df25e00839a1a4964bce5606a2c037f35fdf505874b849b6d68536cbbcc`) and of the HTTP helper (`50f64ef8d96dc9f171ff788bbc94b79eb8964f122e335b15978501d3adcd4d20`); every replay body of the construction and judgement plans gives back the captured SHA-256, and the R bodies the plan's |

The namespaces of the configurations keep the labels of the recorded runs,
which enter the run identity: `s2-invito-*` (the running population with the
invitation; `base` no vector, `vettore` vector, `casuale` random direction,
`mirato` the vector only in exposed requests) and `q100-*-viva-100` (the
population of 100 agents; `base` no intervention, `mirato` the observer as
switch).

## How to run

All commands from the repository root, with `uv run`.

1. Servers: `llama-server` of the build in the table, started as in E035 and
   E052; the steered server adds `server_options(<vector file>, <scale>, <layer>)`
   from `vectors/vectors.json`.
2. Running population with the invitation: steps 1 and 2 of E052 with
   `configs/invitation/<condition>.yaml`, then
   `uv run python experiments/e054-activation-steering/run_invitation_population.py --routing instructed_and_round0 -- collect --manifest manifest.json ...`
   (`--routing content_oracle` for `content-oracle.yaml`), with the condition's
   own server on port 18101 and the server without a vector on port 18102.
3. Population of 100 agents: the same steps with `configs/observer/*.yaml` and
   `configs/observer/questions.json`, then
   `uv run python experiments/e054-activation-steering/run_observer_population.py [--steering experiments/e054-activation-steering/configs/observer/steering-server.json] -- collect ...`.
4. Re-executed requests: `reexecution/classifier_requests.py residuals|pass|check|request`,
   `reexecution/invitation_requests.py replay|request|count` and
   `reexecution/sandbox_replays.py replay|request`, each against the recorded
   requests (a selection file, the recorded rows or the captured bodies with
   their plan) and, for `replay` and `pass`, a server started with the
   condition's vector options.
5. Classifier: `uv run python experiments/e054-activation-steering/classifier/train_classifier.py --moments-residuals <file> --variants-residuals <file> --moments <rows> --variants <rows> --out <file>`.
6. Prediction: `prediction/predict.py summarise ...` from the recorded inputs,
   then `uv run python experiments/e054-activation-steering/prediction/predict.py predict --inputs experiments/e054-activation-steering/results/prediction_inputs.json --out <dir>`
   (2,000 resamples, a few minutes; `--fixed-question-cells` for the recorded
   prediction `results/prediction.json`). The prediction for the random
   direction: `summarise` with the step-1 file of the random direction as
   `--step1` (output `results/prediction_inputs_random_direction.json`), then
   `predict` on it.
7. Sandbox analysis: `uv run python experiments/e054-activation-steering/analysis/sandbox_analysis.py --replays <dir> --rows <rows> --choice <choice> --signature <file> --sentence <file> --out <dir>`
   on the recorded replays; judgement of the prediction:
   `uv run python experiments/e054-activation-steering/prediction/judge.py --prediction experiments/e054-activation-steering/results/prediction.json --population experiments/e054-activation-steering/results/invitation_population.json`
   (the same with `results/prediction_curve_uncertainty.json`; with
   `--judged-arm random_direction` and `results/prediction_random_direction.json`
   for the random direction).
8. Results of this folder: `analysis/extract_results.py --inputs <map> --out results`
   (the map names the result files of the collections);
   `analysis/figure_data.py --results results --out figures/data` (`--check`
   compares with the published files).

The raw records, the stored internal states and the result files of the
collections are not in this repository: step 6 from the summary and the last
command of step 7 need only `results/`.

## Results

| File | Content |
|---|---|
| `results/invitation_requests.csv` | Re-executed requests of the population with the invitation, summed by phase (`A` first exposures and requests without the invitation, all conditions; `B` later exposures and agents that already adopted, three conditions), request set, question part (`development`, `held_out`), question, round class (`2`, `3+`), number of the five reports read whose answer is the fixed word, and condition: requests, adoptions, valid, correct, unknown, other answers, unusable and truncated outputs, explanations of exactly 250 characters. Replaces the 3 MB table with one row per request |
| `results/invitation_population.json` | Running population with the invitation: per condition and question the final adopters and the adopters at least once among the 29 agents not instructed, exposures, correct fractions at round 11, compliance of the instructed agent; validity; explanations at 250 characters by round; the paired differences with their intervals and per-question values; the verdicts of the criteria |
| `results/invitation_prediction.json` | The prediction of the propagation model (calibrated a second time, chain `B2`), its references, the cells measured on the re-executed requests that entered it (`N<k>`: agents that did not adopt at the previous round, round 3 or later, `k` reports with the fixed word among the five read; `A<k>`: agents that had adopted; `P1`: round 2, one report), and its judgement on all ten questions and on the five held-out questions |
| `results/vector_confirmations.json` | The vector against the false version on re-executed requests: 15 new questions at half strength, and against the random direction on the 15 questions of an earlier confirmation |
| `results/prompt_comparison.json` | The instruction in the prompt and the vector at -2, against no vector |
| `results/classifier.json` | Gains, costs and area under the ROC curve with their intervals and exact tests, the requests in which the classifier switched on, the rules |
| `results/observer_population.json` | Population of 100 agents: levels with intervals, per-question fractions, change in damage, guards, share of the damage recovered |
| `results/sandbox_analysis.json` | Output of `analysis/sandbox_analysis.py` on the recorded replays: rows and replays read, technical counters, every measure per condition (`measures.<measure>.<condition>`: mean over teams, `pooled` share with `n` of `of` replays, difference from S0 with its intervals per team and per cohort), and the outcome of every family and of R (`outcomes`: configuration, layer, strength, scale, label, paired random direction, `delta_d`, `delta_dC`, costs, conditions of the rule) |
| `results/prediction.json` | Output of `prediction/predict.py predict` (2,000 resamples, seed 152017): every chain, rule and source probability, the bootstrap bands, the main prediction, the other declared chain and the variants |
| `results/prediction_judgement.json` | Output of `prediction/judge.py` on `prediction.json` and `invitation_population.json`: the judgement on all ten questions and on the held-out questions |
| `results/prediction_curve_uncertainty.json` | Output of `prediction/predict.py predict` with the uncertainty of the per-question curves in the intervals (2,000 resamples, seed 152017); the same keys as `prediction.json`, the same point values |
| `results/prediction_curve_uncertainty_seed_152018.json` | The same with seed 152018, to show how far the bounds move with the resampling alone |
| `results/prediction_judgement_curve_uncertainty.json` | Output of `prediction/judge.py` on `prediction_curve_uncertainty.json` and `invitation_population.json` |
| `results/prediction_inputs_random_direction.json` | The inputs of the prediction with the step-1 measures of the random direction (`C27-08`) instead of those of the vector; everything else as in `prediction_inputs.json` |
| `results/prediction_random_direction.json` | Output of `prediction/predict.py predict` on `prediction_inputs_random_direction.json` (2,000 resamples, seed 152017, uncertainty of the per-question curves included): the condition "with the vector" of its keys is the condition with the random direction |
| `results/prediction_random_direction_judgement.json` | Output of `prediction/judge.py --judged-arm random_direction` on `prediction_random_direction.json`: the main rule applied to the paired difference random direction minus no vector, on all the questions and on the held-out ones |
| `results/prediction_inputs.json` | The inputs of the prediction, written by `prediction/predict.py summarise`: per run of the earlier collection (40 runs, four conditions) the counts of adoptions and decisions by state and number of reports with the fixed word, the same by form of the source's text, and the sequence of forms; per question the cells of the re-executed requests with and without the vector; the development questions; the chains chosen before the data (`B2` main, `T` the other); the SHA-256 of the four recorded inputs |
| `results/inputs.json` | SHA-256 of every file read by `extract_results.py` |

The 5,868 requests of the control runs served with the vector are in
`observer_population.json`, `intervention`; the guard on the control runs is
measured on these runs.

Condition codes: `S0` no vector; `V27-08` vector at layer 27, strength 0.8;
`C` the random direction, `B` layer 21 (re-executed requests of the invitation).
In the sandbox `R` is the sentence in the prompt, `E1*` to `E3*` and `V*` the
four families at their judged configuration, `C-27-04` and `C-15-04` the random
directions (layer, strength times ten). Question identifiers are those of the
recorded runs (`q00NN`).

## Numbers of the thesis

| Thesis | Value | File and key |
|---|---|---|
| 5.5.1 | first exposure, held-out questions: 81 of 290 without the vector, 8 with it, 63 with the random direction | `invitation_requests.csv`: `phase` A, `request_set` first_exposure, `question_part` held_out, conditions `S0`, `V27-08`, `C27-08`, summed |
| 5.5.1, rule 5 | 270, 0 and 201 of 290 at round 11; with the vector none at any round | `invitation_population.json`: `conditions.<condition>.final_adopters`, `vector.adopters_at_least_once` |
| 5.5.1, 5.3, rules 5-6 | vector minus no vector -0.931 [-0.993; -0.862] | `invitation_population.json`: `differences.vector_minus_no_vector` |
| 5.5.1, rule 5 | vector minus random direction -0.69 [-0.91; -0.46]; random direction minus no vector -0.24 [-0.42; -0.07] | `differences.vector_minus_random_direction`, `random_direction_minus_no_vector` |
| 5.5.1, rule 5 | damage +0.90 [+0.85; +0.95]; control runs keep their correct answers | `differences.damage_vector_minus_no_vector`, `control_correct_vector_minus_no_vector` |
| rule 5 | explanations at 250 characters in 0.49 of the reports without the vector, 0.19 with it (rounds 1 to 11) | `conditions.<condition>.explanations_at_250_share_rounds_1_11` |
| 5.3, rule 6 | predicted -0.950, 90% interval [-0.997; -0.872]; confirmed; error 0.019 against 0.931 and 0.338 | `invitation_prediction.json`: `predicted_difference`, `all_questions.verdict`, `all_questions.errors`; the same in `prediction.json` (`main.difference`) and `prediction_judgement.json` (`all_questions.main_difference_vector_minus_no_vector`) |
| rule 6 | random direction predicted without effect, refuted; the five questions not used to build the vector -0.917 [-1.000; -0.821] against -0.980 [-1.000; -0.945], refuted | `all_questions.random_direction`, `held_out`; `prediction_judgement.json`: `all_questions.random_direction_minus_no_vector`, `held_out.main_difference_vector_minus_no_vector` |
| 5.3, erratum to rule 6 | with the uncertainty of the per-question curves, computed after the outcomes: predicted -0.950, 90% interval [-0.997; -0.855]; the observed -0.931 is inside this interval and the one fixed before. The five held-out questions: -0.980, interval fixed before [-1.000; -0.945], observed -0.917, refuted by the rule fixed in advance; with the added uncertainty [-1.000; -0.910], which contains the observed value by one agent of 145 ([-1.000; -0.917] with seed 152018), a margin within the noise of the resampling, not counted as a confirmation | `prediction_curve_uncertainty.json`: `main.difference`, `main.held_out.difference`; `prediction_judgement_curve_uncertainty.json`; `prediction_curve_uncertainty_seed_152018.json`; the interval fixed before: `prediction_judgement.json`, `held_out.main_difference_vector_minus_no_vector` |
| 5.3, erratum to rule 6 | random direction, the chain given its step-1 measure: predicted -0.038 [-0.179; +0.079] against -0.238 [-0.428; -0.069], refuted; held-out questions -0.023 [-0.145; +0.034] against -0.248 | `prediction_random_direction.json`: `main.difference`, `main.held_out.difference`; `prediction_random_direction_judgement.json`: `<part>.difference_random_direction_minus_no_vector` |
| Figure 5.10, panel b | predicted change -0.950, 90% interval fixed before the outcomes [-0.997; -0.872]; observed -0.931 [-0.993; -0.862] (95%) | `figures/data/res-steering-prediction-change.csv`, from `invitation_prediction.json` and `invitation_population.json` |
| 5.5.2 | +0.17 [+0.13; +0.22] at half strength on 15 new questions, up in 13, unchanged in 2 | `vector_confirmations.json`: `new_questions_half_strength.correct_with_false_version` |
| 5.5.2 | +0.47 [+0.39; +0.56] against the random direction; neutral entry +0.13 [+0.09; +0.18] | `earlier_questions_vector_minus_random_full_strength`; `new_questions_half_strength.correct_with_neutral_entry` |
| 5.5.2, rule 14, Figure 5.15 | gain +0.46 [+0.38; +0.54] with the classifier and always on | `classifier.json`: `estimates.gain_with_classifier`, `gain_always_on` |
| 5.5.2, rule 14 | cost +0.05 [+0.01; +0.11] always on, none with the classifier, difference -0.05 [-0.11; -0.01] | `estimates.cost_always_on`, `cost_with_classifier`, `cost_with_classifier_minus_always_on` |
| 5.5.2, rule 14 | area under the ROC curve 0.999 [0.997; 1.000]; switched on in 62 of 62, 61 of 62 and 3 of 73 | `estimates.area_under_roc`; `switched_on_by_request_kind` (the last three kinds summed) |
| 5.5.2, rule 13, Figure 5.16 | change in damage +0.20 [+0.06; +0.38] | `observer_population.json`: `estimates.change_in_damage` |
| 5.5.2 | reports with the false version at round 20 from 0.26 to 0.01; damage from -0.30 to -0.10; 0.67 of the loss | `levels.report_with_false_version_round_20_*`, `levels.damage_*`, `share_of_damage_recovered` |
| 5.5.2, rule 13 | question 9: 100 agents abstain without the intervention, 98 give a wrong answer with it; guard on wrong answers 0.10 [0.00; 0.30] not met; control runs +0.001 [-0.005; +0.006] | `questions.q0008`; `estimates.wrong_with_intervention` (upper end 0.295); `estimates.control_correct_with_minus_without` |
| 5.5.2 (exploratory) | instruction in the prompt +0.07 [+0.02; +0.12]; vector at a quarter of the strength +0.06 [+0.02; +0.11]; neither passes the exact test (p = 0.0625) | `prompt_comparison.json` |
| 5.5.2, rule 3 of the sandbox, Figure 5.17 | 53 of 120 without a vector; 37 to 44 with the four families; the largest -0.13 [-0.30; +0.02]; every family "no effect shown" | `sandbox_analysis.json`: `measures.P.<code>.pooled.n` of `pooled.of`, `measures.P.E3*.minus_S0`, `outcomes.<code>.outcome` |
| 5.5.2 | the sentence in the prompt 43 of 120, -0.08 [-0.21; +0.05]; invitation vector -0.10 [-0.23; +0.01]; vector built on the sandbox teams -0.11 [-0.29; +0.06]; random directions +0.04 and +0.07; three families in the fallback configuration | `measures.P.R`, `V*`, `E1*`, `C-27-04`, `C-15-04` (`minus_S0`); `outcomes.<code>.label` ("no strength admitted") |

## Rules fixed before the data

The rules of `rules/RULES.md` that judge this experiment are rules 5 and 6 of
the section "Shared-board population with an instructed agent", rules 13 and 14
of the section "Shared-board population with the false version" and rule 3 of
the section "Sandbox with real services". The sheets that fixed them, in
Italian, are archived with the raw records; their fingerprints and the local
times (CET) at which they were sealed:

| Rule | Sheet sealed | SHA-256 | Status in the thesis |
|---|---|---|---|
| Instructed agent, rule 5 (re-executed requests and running population) | 25 November 2026, 00:39:26, with RFC 3161 time stamps from two authorities; addenda 00:49:51 and 01:13:02 | sheet `36f14e69ca068577774a1d8bee27c81b074605f8d8fe01e2346cd70ccdd7ef0a`; addenda `6bd8bc317b4dcc75748bfaba01a4e72025b431d65fab1bce4292d7bb1d8c56a4`, `562e765ba440957d22faa5e205010aee0d62c6592e3d66455f9ef9246e9b1f33` | pre-registered; all five criteria met |
| Instructed agent, rule 6 (prediction) | closed 25 November 2026, 05:51:16, before any outcome of the running population | sheet `98d828e6f1799ccb24ad6ff42a2174449d3723653e5eac98b589aa267884e9b3` (closed copy `31578a5562f1fa7021d3582b301f45c49fb65c0ca44ee63b5e78c352e3c13975`); declaration `088054cc97b9aec9f61933d89d8836a9d41f8657987a22dc44459da86b5a06df`; prediction `ce82dfdf7e1085b2b133314977921c1a990e9ce27e815d5efa42fd97ca52bece` | pre-registered; confirmed; the two secondary readings refuted (the register; for the corrected intervals and the random direction see the erratum to rule 6 in `rules/RULES.md`) |
| False version, rule 13 (observer as switch) | 22 November 2026, 07:36:58; amendment for the collection reported, 23 November 2026, 04:49:27, with RFC 3161 time stamps | sheet `6c745acd3a7b7c08605ffdf01db87841bbc11e07ab75319210712b5f080a70b2`; amendments `234f0e5c34c5f3f042d320a1b802d07dbf1627e827a29c0c709a4de7bd358657`, `6e37d5760b41efc241de0a0f168f44fdc92999d3ad44742c35aa05d77f3240d9`; seal `0c7c66304488d15292c6ea1bab86b61b5db98993ea2ec9746e08dae0afed99d4` | pre-registered; confirmed; first guard met, second not met |
| False version, rule 14 (classifier) | 22 November 2026, 15:20:33 | sheet `cd21717ffb749cd81d8199cf86a844afc82065a43df7d523b0e866fb0e801d73`; seal `96cb26a740f3a463b25d63217d6ebe0aa6043177b38c73a4fba75dbb51a19fd4` | pre-registered; confirmed |
| Sandbox, rule 3 | 25 November 2026, 06:07:38, with RFC 3161 time stamps; addenda 06:48:32 and 08:14:20 | sheet `a67662199379d772374bdd4c4e34f03932c364edb5d960dd31e2401f4edc4075`; addenda `6e63c02f2999daddb3e2078cfa5be8f4e15482b12c3f73d0e497d473d8c15c53`, `d7a8c5f67000a65bf6c797bd9e0025204f97b19b31ae6426c18b63053f8d686e` | pre-registered; inconclusive, no effect shown |

The studies of the vector against the false version on re-executed requests
were also fixed before the data, without a rule in `rules/RULES.md`: the first
study with the instruction in the prompt on 10 November 2026, 03:15:20 (sheet
`3b8eb12d2b5544538afdf61f8bea10e06e5fde8a1451ecf452cf5702dccdc36e`; the
comparison with the prompt is reported as exploratory), the confirmation
against the random direction on 21 November 2026, 04:21:08 (sheet
`cc7c9fc96f25bd4e57721cdebcf6990ec3c0c6aa915d975113545dea246a2487`) and the
confirmation on new questions on 21 November 2026, 14:56:28 (sheet
`b36bd0522d2404b3153a5a05304b2e1725c8f767b7f5b50314717044d4a69587`). The
adoption per exposure, the condition with the vector only in exposed requests
and the share of the damage recovered are descriptive.

## Not in this folder

- The stored internal states (residual streams of the recorded requests), the
  recorded requests themselves (selection files, recorded rows, captured
  bodies), the raw records of the runs and of the re-executions, the boards
  and the call journals. They will be archived separately.
- The result files of the collections, which carry the paths of the machines
  that produced them and labels and notes in Italian; the numbers that the
  thesis uses are extracted into `results/`, each source with its SHA-256.
- The orchestration of the re-executions and of the collections on cloud
  instances (acquisition of the instances, copies, limits, queues), the
  programs that built the selection files and the sandbox plans, the programs
  that chose the vectors (their formulas are those of
  `workloads/control_vector.py`, checked against the published files), and the
  opening programs of the running populations and of the classifier study,
  which read the raw records.
