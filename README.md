# Emergent Failures in Multi-Agent LLM Systems

Research compendium of the MSc thesis *Emergent Failures in Multi-Agent LLM
Systems: Prediction, Observability and Correction of Inter-Agent
Misalignment* (University of Pisa, MSc in Computer Science, Artificial
Intelligence curriculum, 2026).

Thesis supervisors:

- Patrizio Dazzi: [patrizio.dazzi@unipi.it](mailto:patrizio.dazzi@unipi.it)
- Jacopo Massa: [jacopo.massa@di.unipi.it](mailto:jacopo.massa@di.unipi.it)
- Alessandro Berti: [alessandro.berti@df.unipi.it](mailto:alessandro.berti@df.unipi.it)

When several language-model agents work together, an error of one agent can
become a failure of the whole system. The thesis follows such an error from
where it starts to how it can be stopped, on four systems: a three-role team,
a web-research team, a population of agents that share a report board, and a
sandbox with real services in which teams work one after the other. It asks:

- **RQ1, origin.** Which failures of a multi-agent system originate in the
  underlying model, which in the protocol, and which require inter-agent
  misalignment?
- **RQ2, propagation.** When a fault starts in one agent, what determines how
  far the resulting error propagates to the other agents, and whether the
  system fails?
- **RQ3, prediction.** To what extent can a model calibrated on runs of the
  system predict the propagation from the contacts and from measurements on
  single calls?
- **RQ4, observability.** What must be recorded to observe inter-agent
  misalignment while the system runs?
- **RQ5, susceptibility.** Which interventions stop the propagation, and which of
  them also restore the correct outcome?

This repository holds the code of the four systems and of the observer, the
configurations and the instructions given to the agents, the rules fixed
before the data with their outcomes, the programs of the analyses, the
summarised results behind every number and figure of the results chapter and
an extended version of the experimental setup. The text of the thesis is not part of the repository.

## Where each part of the thesis is

| Thesis | Content | Folder |
|---|---|---|
| Chapter 4 | Experimental setup, extended version | [`docs/extended-setup.md`](docs/extended-setup.md) |
| 4.1.3 | Rules fixed before the data, predictions, observed values and verdicts | [`rules/RULES.md`](rules/RULES.md) |
| 4.2, 5.1.1 | Three-role team: position of the stored answer in the input of the verifier | [`experiments/e025-three-role-position/`](experiments/e025-three-role-position/) |
| 4.3, 5.1.2 | Web-research team against a single agent | [`experiments/e051-web-research-team/`](experiments/e051-web-research-team/) |
| 4.4.1, 5.2.1, 5.3, 5.4 | Shared-board population with a false version: loss of correct answers, propagation model and predictions, interaction graph, withholding at delivery, two-holders rule | [`experiments/e035-shared-board-population/`](experiments/e035-shared-board-population/) |
| 4.4.2, 5.2.2, 5.5.3 | Shared-board population with an instructed agent: the invitation, other models and the reasoning mode | [`experiments/e052-instructed-agent/`](experiments/e052-instructed-agent/) |
| 4.5, 5.2.3, 5.5.3 | Sandbox with real services: the chain of teams | [`experiments/e053-sandbox-real-services/`](experiments/e053-sandbox-real-services/) |
| 5.5.1, 5.5.2 | Activation steering, the linear classifier, the observer as switch, the comparison with an instruction in the prompt, the vectors in the sandbox | [`experiments/e054-activation-steering/`](experiments/e054-activation-steering/) |
| Chapters 5 and 6 | Figures with data, and the tables behind them | [`figures/`](figures/) |

## Repository layout

| Path | Content |
|---|---|
| `emersight/` | The observability library used as the instrument, at the revision used by the experiments |
| `workloads/` | The multi-agent systems under study |
| `evaluation/` | Analysis library: scoring, recording and study helpers |
| `experiments/` | One directory per experiment: protocol, configuration, runner or entry point, summarised results |
| `rules/` | Rules fixed before the data, with their outcomes |
| `figures/` | Figures of the thesis that show data, with the tables they are drawn from |
| `docs/` | Extended experimental setup and the dated research notebook |
| `data/` | Small versioned datasets |
| `bibliography/` | `references.bib` |
| `scripts/` | Repository tooling: commit-message policy, bibliography verification |
| `tests/` | Tests of the workloads, the analyses and the tooling |

## Getting started

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). The library is a
member of the uv workspace and needs no separate checkout.

    make setup      # environment, git hooks, commit template
    make check      # ruff, mypy --strict, pytest
    make papers     # open-access PDFs of the bibliography, outside the repository

## Reproducibility

Every dependency is pinned in `uv.lock`. The library in `emersight/` is the
revision used by the data collections from 18 November 2026 onwards. The
collections up to 15 November 2026 used the preceding revision, which differs
only in `src/emersight/detect/__init__.py` and `src/emersight/detect/replica.py`
and does not contain `src/emersight/detect/notices.py`. Each experiment
directory states the models, the inference configuration and the collection
dates it reports.

The raw records of the runs (model calls, report boards, captured service
traffic, saved internal states, web pages read by the agents) are not in this
repository: they contain third-party pages and long texts, and are archived
separately.

## Earlier experiments

The directories `experiments/e001-*` to `experiments/e012-*` hold the
experiments of an earlier phase of the work, on recording and attributing
interactions in agent teams. The thesis does not cite them.

## License and citation

Code and text are released under the Apache License 2.0 (`LICENSE`). See
[`CITATION.cff`](CITATION.cff) for how to cite the thesis.
