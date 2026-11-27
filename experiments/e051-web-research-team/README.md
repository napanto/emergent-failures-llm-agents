# E051: web-research team against a single agent

The web-research team of the thesis (Section 4.3) and its results (Section
5.1.2, Figures 5.3 and 5.4). A team of the Microsoft Agent Framework
(`microsoft2026agentframework`) with its Magentic orchestration
(`microsoft2026magenticorchestration`), an implementation of the coordinator
scheme of Magentic-One (`fourney2024magenticone`), answers SealQA questions
(`pham2026sealqa`) by searching and reading the web pages saved for each
question. A coordinator, a researcher and a coder use the same model. The reference term
is a single agent with the same model and the same three tools. The questions
are how the accuracy and the token cost of the team compare with those of the
single agent, and at which point the wrong runs lose the correct answer. No
fault is injected.

**Status: descriptive.** No rule fixed before the data judges this experiment,
and `rules/RULES.md` has no table for it. The analysis programs were fixed
after the collections; the grader whose grades the thesis uses, gpt-6-astra,
replaced the grader with which they were first run, so no estimate here is
confirmatory.

## Design

### Systems

| System | Agents | Tools |
| --- | --- | --- |
| Team (`team`) | `MagenticManager` (the coordinator), `ResearcherAgent`, `CoderAgent` | the researcher: `search_documents`, `read_document`; the coder: `run_python`; the coordinator: none |
| Single agent (`single_agent`) | `Assistant` | `search_documents`, `read_document`, `run_python` |

At every round the coordinator updates a progress ledger, names the member that
acts next and writes its instruction; the member receives only that
instruction, uses its tools and returns a report in free text. At the end, or
at a limit, the coordinator writes the final answer. The limits are those of
the library sample: at most 10 rounds, 3 stalls and 2 resets. The prompts of
the members are those of the Python sample of the Magentic orchestration in
the library documentation (`microsoft2026magenticorchestration`), and the prompts of the coordinator are those of the
package, with two added sentences: a reasoned answer that the information
cannot be found in the sources also satisfies the request, and the coder has
no network access and works only on what is in the messages. All the texts
are in `prompts/agents.json`. Every parameter of the collections is in
`config.json`.

The tools (`workloads/web_tools.py`) search only the pages saved for the
question: BM25 over parts of 1,500 characters of the pages, five parts per
search, three consecutive parts per reading, Python in an empty directory with
a limit of 20 seconds. A context guard is the same in both systems: a tool call
that would bring the input of an agent beyond two thirds of the context window
is refused, and a model call is not sent when fewer than 2,350 tokens would
remain for its output below two thirds of the window (`config.json`,
`context_guard`).

### Questions

SealQA, Seal-Hard split: 254 factual questions. The LongSeal configuration of
the same dataset distributes with every question the web pages saved by the
authors of the benchmark: its gold pages and up to 30 other pages. Without
duplicate addresses, the saved collections have 25.9 pages per question on
average, from 5 to 32. A question is identified by its zero-based row index in
the Seal-Hard split (`results/question_sets.json`). The 12 questions of a preliminary test and the
59 questions whose answer changes within a year are left out; the other 183
are the question set. Of these, 110 are development questions, used while the
system and the analyses were developed, and 73 form a held-out set; the
division is `random.Random(20261121).sample(sorted question set, 110)` for the
development questions.

### Collections

| Collection | Model | Questions | Runs | Replicates | Date |
| --- | --- | --- | --- | --- | --- |
| Main | Qwen3.6-35B-A3B, reasoning off | 183 | 366 team, 366 single agent | 15, 16 | 24 November 2026 |
| gpt-6.1-terra in every role | gpt-6.1-terra, reasoning on (effort medium) | 73 held-out | 146 team, 146 single agent | 1, 2 | 24 November 2026 |
| Earlier collections | Qwen3.6-35B-A3B, reasoning off | 183 | 732 team (two collections), 366 single agent | team 11-14, single agent 11, 12 | 21 November 2026 |

The earlier collections have a smaller context window, a smaller output limit
and another sampling (table below); the thesis uses them only for the count of
the third error class. The main collection also ran continuations of every
team run that the thesis does not report; they are not part of this folder.

## Models and inference configuration

| Collection | Model | Reasoning | Sampling | Engine and machine | Output limit; context |
| --- | --- | --- | --- | --- | --- |
| Main | Qwen3.6-35B-A3B, `UD-Q4_K_XL` | off | temperature 0.7, top-p 0.80, top-k 20, min-p 0, presence penalty 1.5 | llama.cpp b11889 (commit `d854d98ba`), H100 instances, one request at a time, server restarted before every run | 32,768 tokens; one slot of 262,144 tokens |
| gpt-6.1-terra | gpt-6.1-terra | on, effort medium | set by the provider | OpenAI API, standard tier, implicit prompt cache | 16,384 tokens, reasoning included; set by the service |
| Earlier | Qwen3.6-35B-A3B, `UD-Q4_K_XL` | off | temperature 0.7, top-p 0.95, top-k 40, min-p 0.05 | llama.cpp, L40S instances, one request at a time | 4,096 tokens; one slot of 65,536 tokens |

The sampling parameters are written in every request of the main collection
and checked against the defaults of the server, and every call carries a seed
derived from the question, the system, the replicate and the ordinal of the
call. The server command of the main collection, without its paths, address
and port, is in `config.json` (`server_flags`). Library versions:
agent-framework-core 1.26.0, agent-framework-orchestrations 1.4.2,
agent-framework-openai 1.18.2.

## Grades and labels

- **Grade.** gpt-6-astra (reasoning effort max, Batch API) grades the final
  answer of every run with the grading prompt published with SealQA
  (`prompts/grader.txt`, the SimpleQA template): `CORRECT`, `INCORRECT` or
  `NOT_ATTEMPTED`. A run with no final answer is `NOT_ATTEMPTED` without a
  call. A run is correct when its grade is `CORRECT` and it ended with status
  `ok`; every other run is wrong.
- **Decisive part.** gpt-6.1-terra (effort low), given the reference answer,
  marks once per question and gold page which parts of the page are needed to
  derive the reference answer (`prompts/decisive_part_labeller.txt`). A
  decisive part is a key part of a gold page whose support is full or partial.
  A run has a decisive part returned when one of its tool calls returned one.
- **Reports of the members.** gpt-6-astra (effort max), without the reference
  answer, reads the reports of a team run and returns the answer asserted by
  the last member report that asserts one (`prompts/report_reader.txt`); this
  answer is compared with the reference answer by a string rule. In the main
  collection the grader made 112 readings of team runs: 103 runs chosen by a
  first reading by gpt-6.1-terra, and 9 runs added by a report-length rule
  (wrong runs with a decisive part returned and at least one report longer
  than 6,000 characters, not chosen by the first reading).
- **Error class of a wrong run**, from the labels above, in this order:
  `not_returned` (no tool returned a decisive part); `reported_and_lost` (a
  decisive part was returned, the reports were read, and the answer asserted by
  the last member report that asserts one matches the reference answer by the
  string rule); `returned_not_derived` (every other wrong run, including the
  team runs whose reports were not read). The single agent has no reports, so
  it has only the first and the third class. `reported_and_lost` is defined on
  the last member report alone: it does not check that the final answer of the
  coordinator differs from the reference answer. A run in this class is wrong
  by its grade, and its final answer may still state the reference answer
  together with other incorrect statements, which the grading prompt counts as
  incorrect (see "Final answers that state the reference answer"). The count
  of `reported_and_lost` is a lower bound: 91 of the 103 team runs in
  `returned_not_derived` were not read.
- **Final answers that state the reference answer.** A descriptive analysis
  made after the data, on every wrong run of the main collection (229 of the
  team, 235 of the single agent). gpt-6-astra (reasoning effort max, Flex
  tier, no storage, strict JSON schema; `analysis/final_answer_class.py`)
  reads the final answer with the question, the reference answer and its
  accepted alternative forms, with the prompt
  `prompts/final_answer_class.json` (SHA-256 of instructions, template and
  schema serialised with sorted keys:
  `487b1846aa9bfdf7222b4cf131bf171abc3ec964e376ed95f792050e53b448bb`,
  fixed before any call), and returns three booleans:
  `states_reference_as_answer` (the final answer gives the reference answer,
  or an accepted form of it, as its answer, also when it adds other statements;
  not when the reference is one option among several, one element of a
  combined answer, or a rejected candidate), `other_incorrect_or_contradicting`
  and `abstains`. One call per wrong run, 464 calls on 26 November 2026, all
  completed and parsed. A trial on 18 team runs whose outcome had been read by
  hand before the calls agreed on 17; the run that differs (question 165,
  replicate 15) gives a combined answer, which the prompt counts as not stating
  the reference, and it keeps the label of the model. The classes of a wrong
  run are then, in this order: `states_reference` (the new class);
  `not_returned`; `reported_and_lost`; for the team, `returned_not_read` (the
  reports were not read, so the passage between the members was not checked)
  and `returned_read_not_derived`; for the single agent,
  `returned_not_derived`. Shares are over the wrong runs of each system, with
  95% Wilson intervals over runs; the runs of one question are not
  independent, so the intervals are narrower than intervals over questions,
  and `results/final_answer_classes.json` gives the number of questions of
  every class.

## Statistical unit and estimators

The question. Both systems run twice on every question, and a comparison is
paired by question. Every interval is a 95% percentile interval over 10,000
bootstrap resamples of whole questions (`evaluation/web_team_study.py`):

- accuracy difference: per question, the mean accuracy of the team over its
  two runs minus that of the single agent; mean over questions (seed
  20261123);
- token ratio: the tokens of the recorded calls of the team, summed over the
  questions, divided by those of the single agent (seed 20261123);
- decisive part returned: per question, the share of team runs with a decisive
  part returned minus that of the single agent; mean over questions (seed
  20261123, one resample at a time);
- accuracy where the part reaches both: on the questions where a decisive part
  is returned to at least one run of each system, the mean accuracy of the
  runs with the part returned, team minus single agent (seed 20261123, one
  resample at a time, the same draws as the previous estimate);
- share of an error class: wrong runs in the class over wrong runs, as a ratio
  of sums over questions (seed 20261124).

## Runners

The runners of the three collections are published as cleaned copies: the logic
is that of the collection, and identifiers, comments and messages are in
English; paths, addresses and the configuration are arguments. It was checked,
without any model call, against the files of the collection: the data
preparation writes the 254 page collections byte for byte; on 60 recorded runs
the runner gives the recorded seed of all 617 live calls checked, its tools
return the recorded result of all 392 live searches and readings, and its
context guard takes the 421 recorded decisions; the events and the evidence
boards of 30 recorded team runs, and their restart points, equal those of the
original modules; and the team, the single agent and the closed-book model
are built by the library at the versions above without contacting a server.

| File | Content | Origin in the runner of the collections (sha256 of the original) |
| --- | --- | --- |
| `run.py` | one run of one arm on one question (`--dry-run` prints the configuration of the run) | `src/corsa.py` (`57a939709f8629503ca89cb1331edf6685fa6131d7937c66c048c60927ff493b`) |
| `harness/transcript.py` | agent names, kind of a coordinator call, page parts in a tool result | the five helpers used by the runner of `src/osservatore.py` (`f3b7b5ac9b4aae317de2557949b9d09b6c0f331df060d1604b4c197bf5fae7f0`) |
| `harness/telemetry.py` | the run as an ordered list of events | the event extraction of `src/telemetria.py` (`806d6b9b71007279fbb1eb10bd881c4151638af52c337eeddcbd7ddd62a75436`) |
| `harness/board.py` | the evidence board and its placebo | `src/bacheca.py` (`2d52308a1e588f8d967c179c616e2f8d12c72cc8045633aae880b4006a86d51b`) |
| `harness/deliveries.py` | the notes for the members of a branch | the texts used by the runner of `src/consegne.py` (`617924e77fb0156387cbb4c7b73d42f32876d22c41b81c2d564a766eb4cbcc2f`) |
| `workloads/web_tools.py` | the three tools | `src/strumenti.py` (`6cb09161761aafd04bc0794c185de9db47e5b2136ca0881060a3830087f19925`) |
| `run_jobs.py` | a batch of runs, with a server restart before every run and one repetition after a technical failure | the run jobs of `pod/lavori.py` (`867fd535895ae56e77431973f83d6c7e070c7036296194663f6e8d80aa0f0f95`) |
| `server.sh` | the llama.cpp server with the flags of the main collection | `pod/server.sh` (`af6b3faa6adb88767e47546a106f525eb051792e1282df927299c57d2176a50a`) |
| `prepare_data.py` | questions and page collections from the SealQA files | the data preparation of the collections (`c8e14a26c59987af6451744a82886f44e96787f176a41227664c8a21ab093f01`) |
| `config/guard.json` | numbers of the context guard | `guardia.json` (`02053c5a527cd1ee2c675594514c655f6e137b899e9f7421987f7b8183125139`), keys in English |
| `config/corrections.json` | output cap, added sentences, ledger schema, retries | `correzioni.json` (`8d077a74f71203c09234b03169fd8eaf87aa5e7643e324b267153dbabc8e1c61`), keys in English |
| `prompts/agents.json` | instructions and descriptions of the agents and the added sentences | `prompts/bracci.json` (`61f57362eca664e8791e10f57aeb1975d8663bb7c27561268aba975924ba952c`) and the three texts of `src/corsa.py` |
| `prompts/grader.txt` | the grading prompt | `prompts/giudizio.txt` (`57d2d3aed6315fcbfe5412121fbffa399f319b8c7e0de8bde258f9381390eb36`), identical |
| `requirements-runner.txt` | the environment of the runner | `requirements.lock` (`a584af59b44a56c46b8c877e68238084f2558dddb6bd7c667e5d3a6f238ccb4a`), with versions instead of local wheel files |

Not published from the runner of the main collection: the post-team arbiter
(`src/sistema.py`) and the observer of the continuations with its notices
(the rest of `src/osservatore.py`, `src/telemetria.py` and `src/consegne.py`),
which the reported runs do not use; a module that loads earlier recorded runs
for analysis (`src/dati.py`); and the tests of an earlier version of the
runner. None of them holds page text or credentials.

**Earlier collections** (`earlier/`). Their runner is the earlier version of
the same runner: no context guard and no explicit sampling, an output limit of
4,096 tokens, at most 10 tool calls per member turn and 25 per single-agent
run, and the prompts of the package without the added sentences. Checked on
all the 1,098 recorded runs: the seeds of all 17,322 live calls, the results
of all 9,008 live searches and readings, and the restart points of the 732
team runs equal those of the records and of the original; the tool caps
agree with the records (the 206 tool rows whose recorded turn count is above
the cap and that were served are parallel calls of one response, whose count
is read when the call returns). The team, the single agent and the
closed-book model are built by the library without contacting a server.

| File | Origin in the runner of the earlier collections (sha256 of the original) |
| --- | --- |
| `earlier/run.py` | `src/corsa.py` (`ac76cf94d7291fc52aa5fcbdd5128c7ecd3d5e562e3ac0ee2728caefc088a8ff`) |
| `earlier/server.sh` | `pod/server.sh` (`469034808ea3397592ef84dd916de699986411cd6bb3ca794c2af18eed67d1f3`) |
| `run_jobs.py` with `--runner earlier/run.py` | the run jobs of `pod/lavori.py` (`78a168a94b46ab85d1d715dff887ac37590929ab3a3a7c42ac1e760d44cfea41`), the same logic as in the main collection |

The earlier collections used the same data preparation, tools and prompts
(`prepare_data.py`, `workloads/web_tools.py`, `prompts/agents.json`); the
other programs of their kit (local grader, pilot, analyses, observer) are not
used by the runs reported here.

**gpt-6.1-terra collection** (`terra/`). Its runner is the runner of the
main collection adapted to the OpenAI API (the differences are listed in the
docstring of `terra/run.py`): the requests go to a loopback adapter
(`terra/adapter.py`), the only process that holds the key, read from
`OPENAI_API_KEY`; a driver (`terra/driver.py`) runs the lists and starts the
adapter. The page collections of this collection are those of the 73
held-out questions without 18 pages that share at least 50 specific 13-grams
with the saved pages of another benchmark prepared for the collections
(`terra/excluded_pages.json`; none is a gold page); `terra/build_package.py`
writes them. Checked without any call to the provider: the package holds the
73 page files of the collection byte for byte; on all the 292 recorded runs
of the team and the single agent, the tool guard takes all 3,325 recorded
decisions and the tools return the recorded result of all 3,309 live
searches and readings; the local token count equals that of the original on
120 request bodies, and the body sent to the provider equals that of the
original on 30 bodies; the driver writes the run lists of the pilot and of
the collection in the recorded order; and the library builds the three arms
without contacting a server.

| File | Origin in the runner of the gpt-6.1-terra collection (sha256 of the original) |
| --- | --- |
| `terra/run.py` | `kit/src/corsa_api.py` (`4d15b89facb7f080e1a3b0f454f2fe179209c04b8345eeed65df584435d93b78`) |
| `terra/adapter.py` | `adapter_api.py` (`9e10b00e9987111751d8e046ad3b2d0f9ca01aeef499bf8270679e2f0d51026d`), with the cap counted in tokens |
| `terra/driver.py` | `driver_api.py` (`2b579901d17d70e31c959032e685befe61b5a151cc749ce154a2b584ae860404`), without its projection of the remaining collection; the cap is the token cap of the adapter |
| `terra/search.py` | the search module of the collection (`0897b3b974ae9f145302be0d0d33a4c03761b1cea4bb39693876688d3510c438`) |
| `terra/build_package.py` | the package builder of the collection (`4710e024638e34fc9e309588ab8bd349a34691d6be35b930111b7c6865b7504c`) |
| `terra/excluded_pages.json` | the exclusion list of the package (`903d9c7902322454938a9169339dbdd2dc90ce0aaff13e0550883945812518f8`), page identifiers only |
| `terra/config.json`, `terra/corrections.json`, `terra/guard.json` | `config.json` (`02788ea3638cbd89c6ccb1c2684eef7c946d418d26d54fc4b4511035ccf57ece`), `kit/correzioni.json` (`5cc175aed061e79d010dda8b182cb6ca0ae9b3cd830fb578f1d155b0d3c1035a`), `kit/guardia.json` (`d01696544578aa6842c8b9ea7b56ce1d3a080d53d42dfec38d7c5eabcab04fca`), keys in English |
| `terra/requirements.txt` | the environment of the collection (`f3283499ac8c10ddbdfcc07266f67039695d9f3de68ce792030577cba7e5841f`), versions instead of local wheel files |

Not published from this collection: the counters of its validity check and
the program that opened its results (the thesis uses the grades of
gpt-6-astra instead), a key test, a file manifest, the comparison of the
pages with the other benchmark, and the fake server of its dry tests. None of
them holds page text or credentials.

The record written by the runner keeps the field names and labels of the
records of the collection, so that the records of the collection and new
records have one format, and the arm and branch labels enter the seed of
every call. The labels in Italian are identifiers:

| Label | Meaning |
| --- | --- |
| `squadra`, `solo`, `chiuso`, `ramo`, `prova` | arms: team, single agent, closed book, branch, test |
| `naturale` | branch label of a run that is not a branch |
| `ultima_scheda`, `primo_membro` | restart points: last progress-ledger request, first member call |
| `domanda`, `domanda_data`, `neutro`; `bacheca`, `bacheca_a_caso`; `avviso`, `membro`, `turno_in_piu`, `f7` | deliveries: the question, the question with the date, a neutral note; the board and its placebo; a notice to the coordinator, a member note, the extra turn, the tool-limit message |
| `rifatta`, `replay-rifatta`, `rifatta_in`, `ritenta_di` | a first attempt stopped at the output cap, its replay, the call that repeated it, the call that it repeats |
| `tetto`, `tetto_richiesto`, `spazio`, `schema_scheda` | output cap applied and requested, space below two thirds of the context, ledger schema sent |
| `contesto`, `guardia_contesto` | error class and flag of a run ended by the context guard |
| `tentativi`, `correzioni` | counts of the retries; the corrections file of the run |
| `limite`, `risposta_al_limite`, `round_al_limite`, `ripartenze_al_limite`, `limite_libreria` | round or reset limit reached (`round`, `ripartenze`, `nessuno`), final answer at the limit, counters at the limit; stop of the library |
| `tool_guard`: `r_strumento`, `riserva_uscita`, `minimo_tetto`, `tetto_massimo`, `spazio_per_chiamata`, `conteggi`, `conteggio_*` | reserves of the tools, output reserve, minimum and maximum cap, space per call, prompt counts |
| `sonda_soglia` | block of the threshold probe (`--threshold-probe`) |
| `nessuno`, `neutro`, `avviso` (earlier runner) | branch notices: none, neutral, the observer's |
| `tetto_corsa`, `adattatore`, `limite_senza_risposta`, `mancante`, `timeout` (gpt-6.1-terra) | error classes: cap per run, a call refused by the adapter, a limit without a final answer, two technical failures, a timeout |
| `risposta_dichiara`, `conteggio_locale`, `campionamento` (gpt-6.1-terra) | what each response declared (codes, attempts, 429 waits, model, tier), the local token count against the usage, the sampling |
| ledger rows (gpt-6.1-terra): `tipo` (`riserva`, `chiamata`), `token_ingresso`, `token_uscita`, `token_cache_letti`, `token_cache_scritti`, `token_ragionamento`, `tier_chiesto`, `tier_riportato`, `trial`, `tentativo` | reservation or call, input, output, cached, cache-write and reasoning tokens, tier asked and returned, run id, attempt |

## How to run

A collection needs the SealQA files ("Obtaining SealQA"), a llama.cpp server
with the weights above (`server.sh`), and a Python 3.12 environment with
`requirements-runner.txt`, run from a checkout of this repository
(`server.sh` reads the paths of the server binary and of the weights from
`LLAMA_SERVER` and `WEIGHTS`). The raw records of the runs,
the grades and the readings are not in this repository (see below); from them,
`analysis/extract_runs.py` writes the per-run tables, and the rest runs from
`results/` alone:

```sh
# Data and one run of the team (replicate 15 of question 64), or a batch of runs.
python experiments/e051-web-research-team/prepare_data.py --sealqa SEALQA_DIR --out DATA
python experiments/e051-web-research-team/run.py --arm team --question 64 --rep 15 \
  --data DATA --base-url http://127.0.0.1:8080/v1 --out RUNS/team/q064-r15.json.gz
python experiments/e051-web-research-team/run_jobs.py --root RUNS --batch BATCH.jsonl \
  --data DATA --server-script experiments/e051-web-research-team/server.sh \
  --base-url http://127.0.0.1:8080/v1
# Earlier collections: the same with --runner .../earlier/run.py and earlier/server.sh.
# gpt-6.1-terra: the package, the run list, then the runs (key in OPENAI_API_KEY; the
# tokenizer file of tiktoken in TIKTOKEN_CACHE_DIR; a cap in tokens in ROOT/CAP-TOKENS).
python experiments/e051-web-research-team/terra/build_package.py --data DATA \
  --question-sets experiments/e051-web-research-team/results/question_sets.json \
  --excluded experiments/e051-web-research-team/terra/excluded_pages.json --out PACKAGE
python experiments/e051-web-research-team/terra/driver.py prepare --phase collection --root ROOT \
  --question-sets experiments/e051-web-research-team/results/question_sets.json
python experiments/e051-web-research-team/terra/driver.py run --phase collection --mode hosted \
  --root ROOT --package PACKAGE \
  --question-sets experiments/e051-web-research-team/results/question_sets.json

# Per-run tables from the raw records and the label files (main collection;
# the docstring gives the options of the other two collections).
uv run python experiments/e051-web-research-team/analysis/extract_runs.py \
  --team-dir RUNS/team --single-agent-dir RUNS/single_agent --replicates 15,16 \
  --grades GRADES.jsonl --page-labels PAGES.jsonl --readings READINGS.jsonl \
  --question-sets experiments/e051-web-research-team/results/question_sets.json \
  --questions development,held_out --out experiments/e051-web-research-team/results/runs_main.csv

# Estimates, then the data of Figure 5.3 (--check compares instead of writing).
uv run python experiments/e051-web-research-team/analysis/estimates.py \
  --results experiments/e051-web-research-team/results
uv run python experiments/e051-web-research-team/analysis/figure_data.py \
  --results experiments/e051-web-research-team/results --out figures/data --check

# Final answers read by gpt-6-astra (key in OPENAI_API_KEY; TEXTS.jsonl holds, per
# wrong run, question, system, replicate, question_text, reference, alternatives,
# final_answer), the labels without text, then the counts and the figure data.
uv run python experiments/e051-web-research-team/analysis/final_answer_class.py label \
  --texts TEXTS.jsonl --out LABELS --cap-tokens N
uv run python experiments/e051-web-research-team/analysis/final_answer_class.py table \
  --labels LABELS/labels.jsonl --out experiments/e051-web-research-team/results/final_answer_labels.csv
uv run python experiments/e051-web-research-team/analysis/final_answer_class.py count \
  --results experiments/e051-web-research-team/results \
  --figure figures/data/res-error-types-final-answer.csv --check
```

`tests/test_web_team_study.py` recomputes `summary.json` from the per-run
tables and the two files of Figure 5.3 from `summary.json`, byte for byte.
`tests/test_e051_final_answer_class.py` checks the prompt against its SHA-256
and recomputes `final_answer_classes.json` and its figure file from the labels
and `runs_main.csv`, byte for byte.

## Results

| File | Content |
| --- | --- |
| `results/question_sets.json` | Row indices of the development, held-out, changing-answer and preliminary questions, and the rule of the division |
| `results/runs_main.csv` | Main collection, one row per run: `question`, `question_set`, `system`, `replicate`, `status`, `technical_error`, `grade`, `decisive_part_returned`, `total_tokens`, `error_class`, `reports_read`, `member_stated_reference` |
| `results/runs_terra.csv` | gpt-6.1-terra collection, one row per run: `question`, `question_set`, `system`, `replicate`, `status`, `grade`, `total_tokens` |
| `results/runs_earlier.csv` | Earlier collections, with the columns of `runs_main.csv` |
| `results/summary.json` | Every estimate below, written by `analysis/estimates.py` |
| `results/final_answer_labels.csv` | The three labels of gpt-6-astra for every wrong run of the main collection: `question`, `system`, `replicate`, `states_reference_as_answer`, `other_incorrect_or_contradicting`, `abstains` (0 or 1) |
| `results/final_answer_classes.json` | By system and class: wrong runs, share with its 95% Wilson interval, number of questions, and how many runs of the class carry the other two labels; written by `analysis/final_answer_class.py count` |

`reports_read` and `member_stated_reference` are empty for the single agent;
`member_stated_reference` is empty for a team run whose reports were not read.
No file holds the text of a question, of an answer, of a page or of a report.

## Numbers of the thesis

Keys of `results/summary.json`; `main` is `main_collection`, `terra` is
`terra_collection`, `earlier` is `earlier_collections`.

| Section 5.1.2 | Value | Key |
| --- | --- | --- |
| Team minus single agent, accuracy, 183 questions | +0.016 [−0.044; +0.079] | `main.accuracy.all.team_minus_single_agent` |
| Token ratio, team over single agent | 5.09 [3.99; 6.56] | `main.token_ratio.all` |
| gpt-6.1-terra, accuracy difference, 73 held-out questions | +0.007 [−0.048; +0.055] | `terra.accuracy.team_minus_single_agent` |
| gpt-6.1-terra, token ratio | 5.90 [4.33; 8.36] | `terra.token_ratio` |
| Decisive part returned, team minus single agent | +0.131 [+0.074; +0.191] | `main.decisive_part.all.returned` |
| Accuracy where the part reaches both, 101 questions | −0.069 [−0.156; +0.016] | `main.decisive_part.all.accuracy_where_returned` |
| The same on the held-out questions (41 of the 73 have the part returned to both) | −0.195 [−0.321; −0.077] | `main.decisive_part.held_out.accuracy_where_returned` |
| The same on the development questions (60 of the 110) | +0.017 [−0.096; +0.135] | `main.decisive_part.development.accuracy_where_returned` |
| Accuracy difference over all runs, held-out questions | −0.041 [−0.144; +0.062] | `main.accuracy.held_out.team_minus_single_agent` |
| Wrong runs of the team in which the last member report states the reference answer (string rule) | 18 of 229 | `main.error_classes.team.classes.reported_and_lost` |

Classes with the final answers read by gpt-6-astra (Section 5.1.2), keys of
`results/final_answer_classes.json` under `classes`:

| Class | Team | Single agent | Key |
| --- | --- | --- | --- |
| Final answer states the reference answer, with other incorrect statements | 31 of 229, 0.135 [0.097; 0.186] | 26 of 235, 0.111 [0.077; 0.157] | `<system>.states_reference` |
| No decisive part returned | 102 of 229, 0.445 [0.382; 0.510] | 144 of 235, 0.613 [0.549; 0.673] | `<system>.not_returned` |
| Returned and not derived (team: reports read) | 10 of 229, 0.044 [0.024; 0.079] | 65 of 235, 0.277 [0.223; 0.337] | `team.returned_read_not_derived`, `single_agent.returned_not_derived` |
| Reported and lost by the string rule | 4 of 229 (2 on reading), 0.017 [0.007; 0.044] | (no reports) | `team.reported_and_lost` |
| Returned, reports not read | 82 of 229, 0.358 [0.299; 0.422] | (no reports) | `team.returned_not_read` |

Of the 18 team runs labelled `reported_and_lost` in `runs_main.csv`, 14 have a
final answer that states the reference answer: the answer is not lost between
the member and the coordinator. The four final answers that remain were read
after the analysis. Two do not belong to the class: in one the member does not
state the reference answer, and in one the member and the coordinator give the
same answer. In the other two the coordinator writes an answer different from
what the member reports; in one of them the member states the reference answer,
and in the other it lists it next to a second candidate without choosing. The
figure prints this row as "4 of 229 (2 on reading)". The count is also a lower
bound, because the reports of 82 runs were not read. 13 runs with no decisive
part returned (6 of the team, 7 of the single agent) also have a final answer
that states the reference answer; where it comes from is not checked.

Figure 5.3 reads `figures/data/res-decomposition-differences.csv` and
`figures/data/res-decomposition-tokens.csv`, which `analysis/figure_data.py`
writes from `summary.json`, rounding every value once; in
`res-decomposition-differences.csv` the `questions` column gives the number of
questions that enter each estimate. Figure 5.4, the classes of the wrong runs,
reads `figures/data/res-error-types-final-answer.csv`, written by
`analysis/final_answer_class.py count` (rows: 1 states the reference answer,
2 not returned, 3 returned and not derived, 4 reported and lost by the string
rule, 5 returned with the reports not read; `lower_bound` marks row 4 and
`not_checked` row 5, drawn dashed).

## Obtaining SealQA

SealQA is published by its authors on the Hugging Face Hub as the dataset
`vtllms/sealqa` (Apache 2.0 licence). Its dataset card describes three
configurations, each with a `test` split: `seal_0`, `seal_hard` and
`longseal`, loaded with `datasets.load_dataset("vtllms/sealqa",
name="seal_hard", split="test")`. The card describes the benchmark as
updated over time, so the files used here are identified by their revision
and digest:

| File | Content used | sha256 |
| --- | --- | --- |
| `seal-hard.parquet` (configuration `seal_hard`) | questions and reference answers; a question is its row index | `b13fbacabac4b055dcabfae161df4dc661e31e915507324790779d107ab53e7e` |
| `longseal.parquet` (configuration `longseal`) | the saved pages of every question (gold pages and other pages) | `699da5594f3588903ef69f963e5c8251653ef87aae2a8ab743362ad51586c973` |

`seal-hard.parquet` was downloaded from revision
`0e75db526ad93dd039714897b7631afc03510e30` of the dataset repository (last
modified on 4 November 2026). The two files have the same 254 questions with
the same reference answers, row by row.

## What is not in this repository

- **Questions, answers and pages.** SealQA is distributed under the Apache 2.0
  licence with a canary string that asks to keep its content out of training
  corpora. This folder publishes the row indices of the questions and labels
  per run, which carry no text of the benchmark; the questions, the reference
  answers and the saved pages are not copied (see "Obtaining SealQA").
- **Raw records of the runs**: every call with its messages, the tool calls and
  the text of the pages that they returned, which are third-party web pages.
  They will be published separately after a review.
- **Grader and reader outputs**: the grades enter only as the `grade` label of
  each run and the readings only as `member_stated_reference`; the answers
  that they compare are not copied. The readings of the final answers by
  gpt-6-astra enter only as the three labels of `final_answer_labels.csv`; the
  one-line reason of each reading, which may quote the answer, is not copied.
  The labels of the decisive parts are
  left out as well, because they hold free-text notes on the pages and their
  answers.
- **Parts of the runner of the collections** that the reported runs do not
  use, listed under "Runners".
