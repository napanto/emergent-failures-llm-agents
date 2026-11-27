# Development guide

This repository is the research compendium of a thesis: the systems under
study, the experiments that use them, the rules fixed before the data, the
analyses and the bibliography live together so that any claim in the thesis
can be traced to a configuration, a results file and a version of the
instrument. The text of the thesis is not part of the repository. The
conventions below exist to keep that traceability intact.

## Environment

    make setup      # uv sync, git hooks, commit template
    make check      # ruff, mypy --strict, pytest (what CI runs)
    make papers     # fetch open-access PDFs for the bibliography (outside the repo)

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required; `uv.lock` pins
every dependency and CI installs with `--locked`. The instrument,
[emersight](https://github.com/napanto/emersight), is included in `emersight/`
as a member of the uv workspace, at the revision used by the experiments the
thesis reports (see the top-level `README.md`).

## Commit messages

Commits follow [Conventional Commits](https://www.conventionalcommits.org/)
and are checked by `scripts/check_commit_msg.py`, installed as a `commit-msg`
hook by `make setup`:

    <type>(<scope>): <summary>

    <body>

    <footer>

- `type` is one of `feat`, `fix`, `docs`, `refactor`, `perf`, `test`,
  `build`, `ci`, `chore`, `exp` (an experiment run or its results),
  `thesis` (thesis text and figures).
- `scope` names the area touched: `workloads`, `experiments`, `data`,
  `thesis`, `bib`, `notebook`, `repo`.
- The summary is imperative, at most 72 characters, without a trailing period.
- The body explains why the change is needed and what a reader must know to
  evaluate it. It is wrapped at 72 columns. Messages are plain ASCII.
- The footer carries only `Refs:`, `Closes:`, `Fixes:`, `See-also:` or
  `BREAKING CHANGE:` lines. No other trailers are used.
- One logical change per commit. History on `main` is linear: branches are
  short-lived and merged fast-forward after rebasing; published history is
  never rewritten.

## Records

- Day-to-day progress, measurements and open questions go in the dated
  entries of `docs/notebook/`.
- Bibliographic entries in `bibliography/references.bib` are taken from the
  source's own metadata (arXiv API, Crossref, publisher page). Identifiers
  are verified with `make papers`, which compares each arXiv entry's title with
  the one arXiv serves.

## Experiments

Every experiment is a directory under `experiments/` with a `README.md`
(hypothesis, design, metrics), a configuration file, a runner and a `results/`
directory. Results are generated, never edited by hand, and every comparison
reports confidence intervals over a statistical unit declared in the
experiment's README (for task-based experiments, the task). See
`experiments/README.md` for the full protocol.

## Snapshots

The state of the repository that the thesis reports is the published
snapshot: it contains the code, the configurations, the rules and the
summarised results of every experiment the thesis cites, together with the
revision of emersight they used.
