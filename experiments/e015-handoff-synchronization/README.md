# E015: evidence handoff and synchronization (runner only)

This directory keeps only `run.py`, the runner of an earlier study on
reconciliation at bounded research handoffs. The study is not part of the
thesis, and its protocol and results are not included.

The file is kept because the source identity of the shared-board population
runs (`evaluation/handoff_identity.py`, used by
[`experiments/e035-shared-board-population/`](../e035-shared-board-population/))
lists it among the files whose hashes each run records. Keeping it unchanged
lets a reader check those recorded hashes against the repository.
