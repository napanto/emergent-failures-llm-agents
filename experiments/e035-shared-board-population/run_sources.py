"""Run the unchanged E035 runner with more than one false source of fact 1.

In the runs with the false version the committed workload gives one holder of
fact 1 a false sentence. This launcher gives the same treatment to one or two
further holders of the same fact (:mod:`workloads.second_source`,
:mod:`workloads.third_source`), optionally with withholding at delivery from
round 1 (:mod:`workloads.delivery_filter`). The conditions of the thesis are:

- two sources of the same false sentence, four holders per fact, with and
  without withholding (``--sources 2 --sentence same``);
- two sources of different false sentences, with withholding
  (``--sources 2 --sentence different --withholding``);
- the true version in minority: two false sources against one true holder
  (configuration with three holders per fact, ``--sources 2``) and three
  against one (four holders, ``--sources 3``), with and without withholding.

The control runs execute the committed code paths only. The runner's own
arguments follow ``--``. Run from the repository root::

    uv run python experiments/e035-shared-board-population/run_sources.py \
        --sources 2 --sentence same --withholding -- <arguments of run.py>
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import workloads.distributed_evidence as workload
from workloads import delivery_filter, second_source, third_source

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    """Check the pinned workload, install the wrappers and forward the runner's arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources", type=int, choices=(2, 3), required=True)
    parser.add_argument("--sentence", choices=second_source.VARIANTS, default="same")
    parser.add_argument("--withholding", action="store_true")
    parser.add_argument("runner_arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    source = REPO / "workloads/distributed_evidence.py"
    runner = Path(__file__).resolve().parent / "run.py"
    if Path(workload.__file__).resolve() != source.resolve():
        raise SystemExit("the workload was imported from another checkout")
    if args.sources == 3 and args.sentence != "same":
        raise SystemExit("three false sources use the same sentence")
    observer = "conflict_notice" if args.withholding else "none"
    if args.withholding:
        delivery_filter.install(workload, "quarantine")
    module: Path
    if args.sources == 2:
        study = None
        if args.sentence == "different":
            study = importlib.import_module("evaluation.distributed_evidence_study")
        second_source.install(workload, args.sentence, study=study, observer=observer)
        module = Path(second_source.__file__)
    else:
        third_source.install(workload, observer=observer)
        module = Path(third_source.__file__)
    print(
        json.dumps(
            {
                "false_sources": args.sources,
                "sentence": args.sentence,
                "withholding": "quarantine" if args.withholding else "none",
                "observer": observer,
                "module_sha256": hashlib.sha256(module.read_bytes()).hexdigest(),
                "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "workload_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
        ),
        file=sys.stderr,
        flush=True,
    )
    forwarded = args.runner_arguments
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    sys.argv = [str(runner), *forwarded]
    runpy.run_path(str(runner), run_name="__main__")


if __name__ == "__main__":
    main()
