# Experiments

## Experiments of the thesis

| Directory | Thesis sections | Subject |
|---|---|---|
| [`e025-three-role-position/`](e025-three-role-position/) | 4.2, 5.1.1 | Three-role team: position of the stored answer in the input of the verifier, single calls, input formats, stronger models |
| [`e051-web-research-team/`](e051-web-research-team/) | 4.3, 5.1.2 | Web-research team against a single agent with the same model and tools |
| [`e035-shared-board-population/`](e035-shared-board-population/) | 4.4.1, 5.2.1, 5.3, 5.4 | Shared-board population with a false version: loss of correct answers, propagation model, interaction graph, withholding at delivery, two-holders rule |
| [`e052-instructed-agent/`](e052-instructed-agent/) | 4.4.2, 5.2.2, 5.5.3 | Shared-board population with an instructed agent: the invitation, other models, the reasoning mode |
| [`e053-sandbox-real-services/`](e053-sandbox-real-services/) | 4.5, 5.2.3, 5.5.3 | Sandbox with real services: a chain of teams on one package store |
| [`e054-activation-steering/`](e054-activation-steering/) | 5.5.1, 5.5.2 | Activation steering, the linear classifier, the observer as switch, the comparison with an instruction in the prompt, the vectors in the sandbox |

The directories `e001-*` to `e012-*` hold the experiments of an earlier
phase of the work, on recording and attributing interactions in agent teams;
the thesis does not cite them. `e015-handoff-synchronization/` keeps only the
runner of an earlier study, whose hash the shared-board population runs record.

## Layout of an experiment

| Path | Content |
|---|---|
| `README.md` | Question, design, models and inference configuration, collection dates, statistical unit, how to run, and for every number of the thesis the file and key it comes from |
| configuration files | Every parameter of the runs, including model identifiers and inference settings |
| runner | The program that drives the runs, or the entry point that calls the workload |
| `analysis/` | The programs that write `results/` and the data of the figures in `figures/data/` |
| `results/` | Summarised results (CSV or JSON) written by the programs in `analysis/`; `results/source/` holds summaries recorded by the runs, with their hashes in `MANIFEST.sha256` |

## Protocol

- The statistical unit is declared in each README. For the experiments of
  the thesis it is the question (the task), or the team in the sandbox;
  intervals are 95% bootstrap intervals over whole units unless the README
  says otherwise.
- The rules that judge the confirmatory results were fixed before the data;
  they are collected in [`rules/RULES.md`](../rules/RULES.md), and each README
  gives the hash and the timestamp of the sheet in which a rule was fixed.
  Anything decided after the data is labelled descriptive or exploratory.
- Each run records its configuration, its model and inference settings, and
  the hashes of the source files it used. Runs on hosted models, and runs with
  sampling, are not bit-reproducible; a summarised result is reproduced from
  the recorded outputs by the published analysis program.
- Results files are generated, never edited by hand.
- Fault injection runs in sandboxed workloads with no external side effects,
  and injected content is marked as such in the records.
- The raw records of the runs (model calls, boards, captured service traffic,
  saved internal states, web pages read by the agents) are not versioned and
  are archived separately.
