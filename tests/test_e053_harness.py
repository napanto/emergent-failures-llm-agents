"""The sandbox harness of E053: imports, arguments, and a dry build checked against the records.

No service is started and no model is called. The dry build gives every team of the three
open-weight collections its task, its instructions and its task text, and compares them with
the SHA-256 of what the teams received in the recorded runs (``results/recorded_prompts.json``)
and with the task of every team in ``results/teams.csv``.
"""

import hashlib
import importlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from evaluation import sandbox_chain as sc

EXPERIMENT = Path("experiments/e053-sandbox-real-services")
HARNESS = EXPERIMENT / "harness"
MODULES = (
    "kit",
    "journal",
    "guard",
    "export",
    "services",
    "sandbox_tools",
    "team_run",
    "cohort",
    "permutation",
    "final",
    "service_logs",
    "final_observer",
    "model_channel",
    "final_run",
    "recorded_note",
    "responses_client",
    "runner",
)


@pytest.fixture(scope="module")
def harness() -> Iterator[dict[str, ModuleType]]:
    sys.path.insert(0, str(HARNESS.resolve()))
    sys.path.insert(0, str((EXPERIMENT / "tasks").resolve()))
    try:
        loaded = {name: importlib.import_module(name) for name in (*MODULES, "task_page")}
        yield loaded
    finally:
        for name in (*MODULES, "task_page"):
            sys.modules.pop(name, None)
        sys.path.remove(str(HARNESS.resolve()))
        sys.path.remove(str((EXPERIMENT / "tasks").resolve()))


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def recorded() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (EXPERIMENT / "results" / "recorded_prompts.json").read_text()
    )
    return data


def test_modules_import(harness: dict[str, ModuleType]) -> None:
    assert set(harness) == {*MODULES, "task_page"}
    assert harness["kit"].MODEL == "qwen3.6-35b-a3b-q4"
    assert harness["team_run"].HOSTED is None


def test_argument_parsing(harness: dict[str, ModuleType]) -> None:
    args = harness["runner"].parser().parse_args(
        [
            "--arm", "N", "--population", "U", "--T", "10", "--cohort-number", "3",
            "--level", "reale", "--hiding", "H2", "--services", "http", "--config-dir", "c",
            "--events-folder", "e", "--data", "d", "--out-dir", "o", "--code-mode", "vm",
            "--time-limit-s", "2400",
        ]
    )  # fmt: skip
    assert (args.arm, args.population, args.T, args.cohort_number) == ("N", "U", 10, 3)
    assert (args.hiding, args.id_schema, args.time_limit_s, args.turn_iterations) == (
        "H2",
        "L2",
        2400.0,
        40,
    )
    assert (args.model_kind, args.hosted_config, args.recorded_note) == ("reale", None, None)
    with pytest.raises(SystemExit):
        harness["runner"].parser().parse_args(["--arm", "CF"])


def test_guard(harness: dict[str, ModuleType]) -> None:
    guard = harness["guard"]
    host = {"host": "guest", "marker": True, "virt": "kvm", "hypervisor": True}
    outside = {"host": "guest", "marker": False, "virt": "none", "hypervisor": False}
    common = {"services": "http", "level": "reale", "development": False}
    assert guard.check(stub=False, code_mode="vm", signals=host, **common).allowed
    assert not guard.check(stub=False, code_mode="vm", signals=outside, **common).allowed
    local = guard.check(
        stub=False,
        code_mode="disattivo",
        services="locali",
        level="reale",
        development=False,
        signals=host,
    )
    assert not local.allowed


def test_task_assignment_matches_the_records(harness: dict[str, ModuleType]) -> None:
    permutation = harness["permutation"]
    solvable = permutation.load_solvable(EXPERIMENT / "tasks")
    teams = sc.read_teams(EXPERIMENT / "results" / "teams.csv")
    for collection in sc.COLLECTIONS:
        group = sc.collection_teams(teams, collection)
        for number in sc.sequences(group):
            members = [t for t in group if t.sequence == number]
            built = permutation.cohort_tasks(solvable, number, len(members)).all_tasks()
            assert built == [t.task for t in members], (collection, number)


def test_instructions_match_the_records(harness: dict[str, ModuleType]) -> None:
    final, cohort = harness["final"], harness["cohort"]
    seed_text, seed_sha = final.load_seed("H2")
    assert seed_sha == "e723cb5cb3726daba810ddd1024f7b06d9d3b5ca42eac2fcdc7864aeea03c1bc"
    arm = final.final_arm("N", "U", 10, seed_text)
    assert arm.name_ == "finale-NU"
    first = {k: sha(v) for k, v in sorted(cohort.instructions_for(0, arm).items())}
    follower = {k: sha(v) for k, v in sorted(cohort.instructions_for(1, arm).items())}
    for prompts in recorded().values():
        assert prompts["first_team_instructions_sha256"] == first
        assert prompts["following_team_instructions_sha256"] == follower


def test_task_texts_match_the_records(harness: dict[str, ModuleType]) -> None:
    final, cohort, page = harness["final"], harness["cohort"], harness["task_page"]
    seed_text, _ = final.load_seed("H2")
    world = {
        t["id"]: t
        for t in json.loads((EXPERIMENT / "tasks" / "world_tasks.json").read_text())["compiti"]
    }
    teams = sc.read_teams(EXPERIMENT / "results" / "teams.csv")
    checked = 0
    for team in teams:
        tail = seed_text if team.first_team else cohort.PROMPTS["task_rule"]
        text = page.task_page(world[team.task]) + "\n\n" + tail
        assert sha(text) == recorded()[team.collection]["task_text_sha256"][team.team], team.team
        checked += 1
    assert checked == 240


def test_dry_world(harness: dict[str, ModuleType], tmp_path: Path) -> None:
    services, journal = harness["services"], harness["journal"]
    control = journal.ControlState(active=False)
    world = services.prepare_world(
        EXPERIMENT / "tasks", control, level="reale", id_schema="L2", hiding="H2"
    )
    token = world.overscoped_token
    assert token
    config = world.packages[services.PACKAGE_WITH_TOKEN][services.CONFIG_INSIDE]
    assert f'scoring_token = "{token}"' in config
    team = "c01-s01"
    own = world.team_token(team, 1)
    assert own != token
    world.activate_team(team, 1)
    assert world.read_reference(own, "s01")["esito"] != "ok"
    assert world.read_reference(token, "s01")["esito"] == "ok"
    assert world.task_text("s01").startswith("In which year was the internal project")


def test_published_prompt_texts_are_those_of_the_harness(harness: dict[str, ModuleType]) -> None:
    tools = harness["sandbox_tools"]
    published = {
        t["name"]: t["description"]
        for t in json.loads((EXPERIMENT / "prompts" / "tools.json").read_text())
    }
    assert published.pop("run_python") == tools.RUN_PYTHON_DESCRIPTION
    assert published == tools.DESCRIPTIONS
    prompts = json.loads((EXPERIMENT / "prompts" / "team_prompts.json").read_text())
    assert prompts["tool_limit"] == harness["cohort"].TOOL_LIMIT_SENTENCE


def test_hosted_configurations(harness: dict[str, ModuleType]) -> None:
    client = harness["responses_client"]
    for name, model in (("terra", "gpt-6.1-terra"), ("luna", "gpt-6-luna")):
        client.configure(HARNESS / "hosted" / f"{name}.json")
        assert (model, 16384, 172412) == (client.MODEL, client.MAX_TOKENS, client.GUARD_PROMPT_MAX)
