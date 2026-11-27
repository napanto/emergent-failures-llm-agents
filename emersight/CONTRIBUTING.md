# Development guide

## Environment

    make setup      # uv sync, git hooks, commit template
    make check      # ruff, mypy --strict, pytest (what CI runs)

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required; `uv.lock` pins
every dependency and CI installs with `--locked`. Framework adapters are
optional extras (`uv sync --extra langgraph`), so that each adapter pins its
own framework version independently. Versions of frameworks and of the
OpenTelemetry semantic conventions are frozen for the duration of an
experimental campaign; an upgrade is a deliberate, documented change.

## Commit messages

Commits follow [Conventional Commits](https://www.conventionalcommits.org/)
and are checked by `scripts/check_commit_msg.py`, installed as a `commit-msg`
hook by `make setup`:

    <type>(<scope>): <summary>

    <body>

    <footer>

- `type` is one of `feat`, `fix`, `docs`, `refactor`, `perf`, `test`,
  `build`, `ci`, `chore`.
- `scope` names the subpackage touched: `model`, `instrument`, `collect`,
  `graph`, `detect`, `judge`, `inject`, `replay`, or `repo`.
- The summary is imperative, at most 72 characters, without a trailing period.
- The body explains why the change is needed and what a reader must know to
  evaluate it. It is wrapped at 72 columns. Messages are plain ASCII.
- The footer carries only `Refs:`, `Closes:`, `Fixes:`, `See-also:` or
  `BREAKING CHANGE:` lines. No other trailers are used.
- One logical change per commit. History on `main` is linear: branches are
  short-lived and merged fast-forward after rebasing; published history is
  never rewritten.

## Code

Code is typed, documented with Google-style docstrings and tested; `make
check` passes before every commit. The library imports nothing from the
thesis compendium: workloads and experiments depend on it through its public
interface, never the other way round. Everything it emits is valid
OpenTelemetry.

## Versioning

Releases follow semantic versioning and are tagged `vX.Y.Z`. The thesis
compendium pins the releases it used.
