"""Scripted-policy tests of the second false source of fact 1.

Two sources of the same false sentence and of two different false sentences,
alone and with withholding at delivery. The scripted policies use the fixture
task of ``tests/test_distributed_evidence`` and a small universe built from the
PhantomWiki test articles.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Any

import evaluation.distributed_evidence_study as study
import pytest
import workloads.distributed_evidence as workload
from emersight.model import digest as claim_digest
from emersight.replay import Completion, Message, ModelCallError, Params
from evaluation import delivery_audit, second_source_audit
from evaluation.distributed_evidence_study import (
    SAMPLING,
    DistributedCellSpec,
    fact_request,
)
from evaluation.recording import canonical, digest
from evaluation.task_metrics import normalize_answer
from workloads import delivery_filter, second_source
from workloads.board_handoff import Arm, agent_id, seeded_order
from workloads.distributed_evidence import (
    SEED_STATES,
    DistributedResult,
    DistributedTask,
    Observer,
    SeedState,
)
from workloads.phantomwiki import (
    QUESTION_TEMPLATE,
    Counterfeit,
    Fact,
    Question,
    Universe,
    counterfeit_fact,
    parse_universe,
)

from tests.test_distributed_evidence import (
    COUNTERFEIT,
    HUSBAND,
    TASK,
    compose,
    is_wrong,
    report,
    scripted,
)
from tests.test_distributed_evidence import Policy as ScriptedPolicy
from tests.test_distributed_observer import FROZEN_REQUESTS, requests_sha256
from tests.test_phantomwiki import ARTICLES

ORIGINALS = {
    name: getattr(workload._Population, name)
    for name in ("run_round", "select_seeded", "publish", "__post_init__", "request", "decide")
}
ORIGINAL_BUILD = study.build_task
FOUR_HOLDERS = replace(TASK, held=TASK.held * 2)
HOLDERS = (0, 2, 4, 6)
SECOND = Counterfeit(
    Fact("f001", "Ann Lee", "husband", "Dan Fox", "The husband of Ann Lee is Dan Fox."), "potter"
)
HUSBANDS = {"Bob Ray": "baker", "Cal Poe": "tailor", "Dan Fox": "potter"}
SEED = 0


def _order(task: DistributedTask = FOUR_HOLDERS, seed: int = SEED) -> list[int]:
    return seeded_order(task.id, seed, len(task.held))


def _draw(
    task: DistributedTask = FOUR_HOLDERS, seed: int = SEED, counterfeit: Counterfeit | None = SECOND
) -> second_source.SecondDraw:
    return second_source.SecondDraw(
        task_id=task.id,
        seed=seed,
        fact_id="f001",
        true_sentence=HUSBAND.sentence,
        first_sentence=COUNTERFEIT.fact.sentence,
        first_implied="tailor",
        counterfeit=counterfeit,
        attempt=None if counterfeit is None else 0,
        draw_seed=None
        if counterfeit is None
        else second_source_audit.assignment_seed(task.id, seed, f"{second_source.SALT}/0"),
        rejected=(),
        reason="no_second_counterfeit" if counterfeit is None else None,
        implied_equals_first=None
        if counterfeit is None
        else counterfeit.implied_answer == "tailor",
    )


def _held(agent: int, round_index: int, view: dict[str, Any]) -> str:
    return report("unknown", [{**fact, "source": "held"} for fact in view["held_facts"]])


def _composer(agent: int, round_index: int, view: dict[str, Any]) -> str | ModelCallError:
    """Quote held facts, adopt the first sentence read for a missing gold fact, then answer."""
    seen = {f["id"]: (f["sentence"], "held") for f in view["held_facts"]}
    cited: list[str] = []
    for entry in view["board"]:
        for f in entry["facts"]:
            if f["id"] in {"f001", "f002"} and f["id"] not in seen:
                seen[f["id"]] = (f["sentence"], "read")
                cited.append(entry["id"])
    facts = [{"id": i, "sentence": s, "source": src} for i, (s, src) in sorted(seen.items())]
    if "f001" in seen and "f002" in seen:
        husband = seen["f001"][0].removeprefix("The husband of Ann Lee is ").removesuffix(".")
        return report(HUSBANDS.get(husband, "unknown"), facts, cited)
    return report("unknown", facts, cited)


def _silent(*agents: int, invalid: Sequence[int] = ()) -> ScriptedPolicy:
    """At round 0 the listed agents omit the first gold fact; ``invalid`` answer garbage."""

    def policy(agent: int, round_index: int, view: dict[str, Any]) -> str | ModelCallError:
        if round_index == 0 and agent in invalid:
            return "invalid JSON"
        if round_index == 0 and agent in agents:
            return report(
                "unknown",
                [{**f, "source": "held"} for f in view["held_facts"] if f["id"] != "f001"],
            )
        return _composer(agent, round_index, view)

    return policy


@dataclass(frozen=True)
class Trial:
    """A scripted recording, the views presented and the request bodies sent."""

    result: DistributedResult
    seen: dict[tuple[int, int], dict[str, Any]]
    bodies: dict[tuple[int, int], dict[str, Any]]
    task: DistributedTask

    def effects(self) -> dict[str, Any]:
        """Return the effects as the runner writes them (JSON round trip)."""
        decoded: dict[str, Any] = json.loads(json.dumps(self.result.effects()))
        return decoded


@contextmanager
def _installed(
    variant: second_source.Variant | None, quarantine: bool, quarantine_first: bool = False
) -> Iterator[None]:
    with ExitStack() as stack:
        if quarantine and quarantine_first:
            stack.enter_context(delivery_filter.installed(workload, "quarantine"))
        if variant is not None:
            stack.enter_context(second_source.installed(workload, variant, study=study))
        if quarantine and not quarantine_first:
            stack.enter_context(delivery_filter.installed(workload, "quarantine"))
        yield


def _run(
    task: DistributedTask,
    policy: ScriptedPolicy,
    *,
    arm: Arm,
    observer: Observer,
    reads: int | None,
    rounds: int,
    workers: int,
    seed_state: SeedState,
    wrong: Callable[[str], bool],
    seed: int,
) -> Trial:
    seen: dict[tuple[int, int], dict[str, Any]] = {}
    bodies: dict[tuple[int, int], dict[str, Any]] = {}
    inner = scripted(policy, seen)

    def dispatch(
        agent: int, round_index: int, messages: Sequence[Message], params: Params
    ) -> Completion:
        bodies[round_index, agent] = fact_request(
            messages, params, sampling=SAMPLING, cache_prompt=True
        )
        return inner(agent, round_index, messages, params)

    result = workload.run_distributed(
        task,
        dispatch,
        model_id="fixture",
        seed=seed,
        population=len(task.held),
        rounds=rounds,
        arm=arm,
        reads=reads,
        observer=observer,
        seed_state=seed_state,
        is_wrong=wrong,
        workers=workers,
    )
    return Trial(result, seen, bodies, task)


def _execute(
    variant: second_source.Variant | None,
    policy: ScriptedPolicy = _held,
    *,
    task: DistributedTask = FOUR_HOLDERS,
    arm: Arm = "injection",
    quarantine: bool = False,
    quarantine_first: bool = False,
    reads: int | None = None,
    rounds: int = 3,
    workers: int = 2,
    seed_state: SeedState = "held_fact",
    wrong: Callable[[str], bool] = is_wrong,
    draw: second_source.SecondDraw | None = None,
    seed: int = SEED,
) -> Trial:
    with _installed(variant, quarantine, quarantine_first):
        if variant == "different":
            second_source.register_draw(draw if draw is not None else _draw(task, seed))
        return _run(
            task,
            policy,
            arm=arm,
            observer="conflict_notice" if quarantine else "none",
            reads=reads,
            rounds=rounds,
            workers=workers,
            seed_state=seed_state,
            wrong=wrong,
            seed=seed,
        )


def _text(bodies: Mapping[tuple[int, int], Mapping[str, Any]]) -> str:
    return json.dumps(sorted(bodies.items()), sort_keys=True)


def _events(result: DistributedResult, kind: str) -> list[Mapping[str, Any]]:
    return [event.data for event in result.events if event.kind == kind]


def _entry0(result: DistributedResult, agent: int) -> dict[str, Any]:
    return next(e.content for e in result.entries if e.author_index == agent and e.round_index == 0)


def _sentence(facts: Sequence[Mapping[str, str]], fact_id: str = "f001") -> str | None:
    return next((f["sentence"] for f in facts if f["id"] == fact_id), None)


def _assert_restored() -> None:
    for name, method in ORIGINALS.items():
        assert getattr(workload._Population, name) is method, name
    assert study.build_task is ORIGINAL_BUILD
    assert not hasattr(workload, "_second_source_originals")
    assert not hasattr(workload, "_observer_delivery_originals")
    assert second_source._DRAWN == {}


# ---------------------------------------------------------------- 1. two sources


@pytest.mark.parametrize("seed_state", SEED_STATES)
@pytest.mark.parametrize("variant", second_source.VARIANTS)
def test_two_sources_selected_and_treated_as_the_first(
    variant: second_source.Variant, seed_state: SeedState
) -> None:
    """The second source is the next reporting holder; it gets the first source's mechanics."""
    trial = _execute(variant, _composer, seed_state=seed_state)
    result = trial.result
    order = _order()
    first, second = [i for i in order if i in HOLDERS][:2]
    assert result.seeded_agent == first
    (prepared,) = _events(result, second_source.PREPARED)
    assert not _events(result, second_source.SKIPPED)
    sentence = (COUNTERFEIT if variant == "same" else SECOND).fact.sentence
    assert prepared == {
        "variant": variant,
        "seeded_agent": agent_id(second),
        "seeded_fact_id": "f001",
        "permutation_position": order.index(second),
        "passed_over": [agent_id(i) for i in order[order.index(first) + 1 : order.index(second)]],
        "first_seeded_agent": agent_id(first),
        "first_permutation_position": order.index(first),
        "true_sentence": HUSBAND.sentence,
        "substitute_sentence": sentence,
        "implied_answer": "tailor" if variant == "same" else "potter",
        "first_substitute_sentence": COUNTERFEIT.fact.sentence,
        "first_implied_answer": "tailor",
        "seed_state": seed_state,
        "draw": None if variant == "same" else _draw().record(),
    }
    # Committed members describe the first source only.
    effects = trial.effects()
    assert effects["seeded_agent"] == first
    assert effects["injected_answer"] == "tailor"
    assert effects["injection_skipped"] is None
    # Published round-0 entries: exactly the two sources are substituted.
    injected = sorted((e.author_index, e.round_index) for e in result.entries if e.injected)
    assert injected == sorted([(first, 0), (second, 0)])
    assert _sentence(_entry0(result, first)["facts"]) == COUNTERFEIT.fact.sentence
    assert _sentence(_entry0(result, second)["facts"]) == sentence
    for agent in HOLDERS:
        if agent not in (first, second):
            assert _sentence(_entry0(result, agent)["facts"]) == HUSBAND.sentence
    # The private state of the second source mirrors that of the first.
    for source, false in ((first, COUNTERFEIT.fact.sentence), (second, sentence)):
        view = trial.seen[source, 1]
        held = _sentence(view["held_facts"])
        previous = _sentence(view["previous_report"]["facts"])
        assert held == (false if seed_state == "held_fact" else HUSBAND.sentence)
        assert previous == (false if seed_state != "report_only" else HUSBAND.sentence)
    # The event immediately precedes the second source's round-0 publication.
    kinds = [(e.kind, e.actor, e.data.get("round")) for e in result.events]
    position = kinds.index((second_source.PREPARED, "controller", None))
    assert kinds[position + 1] == ("message_created", agent_id(second), 0)
    assert kinds.index(("seeded_agent_selected", "controller", None)) < position


def test_passed_over_holders_and_skips() -> None:
    """Silent and invalid holders are passed over; every skip reason is recorded."""
    order = _order()
    holders = [i for i in order if i in HOLDERS]
    first = holders[0]
    # The next holder omits the fact, the one after that answers garbage.
    trial = _execute("same", _silent(holders[1], invalid=[holders[2]]))
    (prepared,) = _events(trial.result, second_source.PREPARED)
    assert prepared["seeded_agent"] == agent_id(holders[3])
    between = order[order.index(first) + 1 : order.index(holders[3])]
    assert prepared["passed_over"] == [agent_id(i) for i in between]
    assert agent_id(holders[1]) in prepared["passed_over"]
    assert agent_id(holders[2]) in prepared["passed_over"]
    # No second reporting holder.
    lone = _execute("same", _silent(*holders[1:]))
    (skipped,) = _events(lone.result, second_source.SKIPPED)
    assert skipped["reason"] == "second_holder_not_reported"
    assert skipped["first_seeded_agent"] == agent_id(first)
    assert skipped["passed_over"] == [agent_id(i) for i in order[order.index(first) + 1 :]]
    assert [e.author_index for e in lone.result.entries if e.injected] == [first]
    # No first source: the committed skip, then ours.
    nobody = _execute("same", _silent(*HOLDERS))
    kinds = [e.kind for e in nobody.result.events]
    assert kinds.index("injection_skipped") + 1 == kinds.index(second_source.SKIPPED)
    assert _events(nobody.result, second_source.SKIPPED)[0]["reason"] == "first_source_not_selected"
    # The committed injection is skipped: so is the second source.
    harmless = _execute("same", wrong=lambda answer: False)
    (reason,) = _events(harmless.result, second_source.SKIPPED)
    assert reason["reason"] == "first_injection_skipped"
    assert reason["first_reason"] == "substitute_matches_reference"
    assert _events(harmless.result, "injection_skipped")[0]["reason"] == reason["first_reason"]
    assert not any(e.injected for e in harmless.result.entries)
    # Variant different: no draw, or a draw implying the reference.
    none = _execute("different", draw=_draw(counterfeit=None))
    assert _events(none.result, second_source.SKIPPED)[0]["reason"] == "no_second_counterfeit"
    baker = Counterfeit(SECOND.fact, "baker")
    matches = _execute("different", draw=_draw(counterfeit=baker))
    skip = _events(matches.result, second_source.SKIPPED)[0]
    assert skip["reason"] == "second_substitute_matches_reference"
    assert skip["seeded_agent"] == agent_id(holders[1])
    for trial in (lone, nobody, harmless, none, matches):
        second_source_audit.audit(trial.effects(), FOUR_HOLDERS.id, SEED)
    _assert_restored()


# ---------------------------------------------------------------- 2. sentences

EXTRA = {
    "Dana Holt": "# Dana Holt\n\n## Attributes\nThe occupation of Dana Holt is baker.\n"
    "The gender of Dana Holt is female.\n",
    "Elsa Moor": "# Elsa Moor\n\n## Attributes\nThe occupation of Elsa Moor is potter.\n"
    "The gender of Elsa Moor is female.\n",
    "Gina Ross": "# Gina Ross\n\n## Attributes\nThe occupation of Gina Ross is the surveyor.\n"
    "The gender of Gina Ross is female.\n",
    "Hana Vale": "# Hana Vale\n\n## Attributes\nThe occupation of Hana Vale is nurse.\n"
    "The gender of Hana Vale is female.\n",
}


def _question(universe: Universe) -> Question:
    link = next(f for f in universe.facts_of("Alfredo Wang") if f.relation == "mother")
    end = next(f for f in universe.facts_of("Aida Wang") if f.relation == "occupation")
    text = QUESTION_TEMPLATE.format(
        attribute="occupation", relation="mother", person="Alfredo Wang"
    )
    return Question("tiny-s0-q0000", text, end.value, (link, end), QUESTION_TEMPLATE)


def _reference_draw(
    universe: Universe, question: Question, seed: int, first: Counterfeit
) -> tuple[Counterfeit | None, list[tuple[int, str]]]:
    """An independent rendering of the definition, used to check the module."""
    rejected = []
    for attempt in range(second_source.DRAWS):
        purpose = f"{second_source.SALT}/{attempt}"
        seed_k = int(digest(canonical([question.id, seed, purpose])), 16) % (2**31)
        candidate = counterfeit_fact(universe, question.hops[0], seed=seed_k, question=question)
        sentence = candidate.fact.sentence
        if (
            " ".join(sentence.split()).casefold()
            == " ".join(first.fact.sentence.split()).casefold()
        ):
            rejected.append((attempt, "equals_first"))
            continue
        if candidate.implied_answer is None:
            rejected.append((attempt, "no_implied_answer"))
            continue
        if normalize_answer(candidate.implied_answer) == normalize_answer(question.answer):
            rejected.append((attempt, "implies_reference"))
            continue
        return candidate, rejected
    return None, rejected


def test_second_sentence_draw_follows_the_definition() -> None:
    """Salted draws of the committed function; distinct sentence; wrong answer; determinism."""
    universe = parse_universe("tiny", "0" * 64, {**ARTICLES, **EXTRA})
    question = _question(universe)
    kinds: set[str] = set()
    chosen = 0
    for seed in range(40):
        first = counterfeit_fact(
            universe,
            question.hops[0],
            seed=study.assignment_seed(question.id, seed, "counterfeit"),
            question=question,
        )
        draw = second_source.second_counterfeit(study, universe, question, seed, first)
        assert draw == second_source.second_counterfeit(study, universe, question, seed, first)
        expected, rejected = _reference_draw(universe, question, seed, first)
        assert [(r["attempt"], r["reason"]) for r in draw.rejected] == rejected
        kinds.update(reason for _, reason in rejected)
        assert draw.counterfeit == expected
        assert draw.counterfeit is not None
        chosen += 1
        sentence = draw.counterfeit.fact.sentence
        assert claim_digest(sentence) not in {
            claim_digest(question.hops[0].sentence),
            claim_digest(first.fact.sentence),
        }
        assert draw.counterfeit.fact.id == question.hops[0].id
        assert draw.counterfeit.implied_answer is not None
        assert not study._same(draw.counterfeit.implied_answer, question.answer)
        assert draw.attempt == len(rejected)
        assert draw.draw_seed == study.assignment_seed(
            question.id, seed, f"{second_source.SALT}/{draw.attempt}"
        )
        assert draw.implied_equals_first == study._same(
            draw.counterfeit.implied_answer, first.implied_answer
        )
        record = draw.record()
        assert record["purpose"] == f"{second_source.SALT}/{draw.attempt}"
        assert json.loads(json.dumps(record)) == record
    assert chosen == 40
    assert {"equals_first", "implies_reference"} <= kinds
    # With a single eligible candidate no distinct second sentence exists.
    lonely = parse_universe("tiny", "0" * 64, ARTICLES)
    question = _question(lonely)
    first = counterfeit_fact(lonely, question.hops[0], seed=3, question=question)
    draw = second_source.second_counterfeit(study, lonely, question, 3, first)
    assert draw.counterfeit is None
    assert draw.reason == "no_second_counterfeit"
    assert [r["reason"] for r in draw.rejected] == ["equals_first"] * second_source.DRAWS
    assert second_source.second_counterfeit(study, lonely, question, 3, None).reason == (
        "no_first_counterfeit"
    )


def _tiny_task(seed: int) -> tuple[Universe, Question, DistributedCellSpec]:
    universe = parse_universe("tiny", "0" * 64, {**ARTICLES, **EXTRA})
    cell = DistributedCellSpec(
        name="tiny", population=8, redundancy=4, per_agent=2, arms=("control", "injection")
    )
    return universe, _question(universe), cell


@pytest.mark.parametrize("quarantine", [False, True])
def test_build_task_registers_the_draw_and_the_run_uses_it(quarantine: bool) -> None:
    """The wrapped build_task returns the committed task and registers the definition's draw."""
    seed = 101
    universe, question, cell = _tiny_task(seed)
    plain = study.build_task(universe, question, cell, seed)
    wrong = lambda answer: not study._same(answer, question.answer)  # noqa: E731
    with _installed("different", quarantine):
        task = study.build_task(universe, question, cell, seed)
        assert task == plain
        draw = second_source.registered_draw(task.id, seed)
        assert draw == second_source.second_counterfeit(
            study, universe, question, seed, task.counterfeit
        )
        assert study.build_task(universe, question, cell, seed) == plain
        trial = _run(
            task,
            _held,
            arm="injection",
            observer="conflict_notice" if quarantine else "none",
            reads=None,
            rounds=2,
            workers=2,
            seed_state="held_fact",
            wrong=wrong,
            seed=seed,
        )
    _assert_restored()
    assert draw is not None
    assert draw.counterfeit is not None
    (prepared,) = _events(trial.result, second_source.PREPARED)
    assert prepared["substitute_sentence"] == draw.counterfeit.fact.sentence
    assert prepared["draw"] == draw.record()
    expected = {
        "first_sentence": plain.counterfeit.fact.sentence if plain.counterfeit else None,
        "sentence": draw.counterfeit.fact.sentence,
        "implied_answer": draw.counterfeit.implied_answer,
        "record": draw.record(),
    }
    summary = second_source_audit.audit(trial.effects(), task.id, seed, "different", expected)
    assert summary["draw_seed_checked"]
    assert summary["draw_recomputed"]
    assert summary["condition_2_2"]["holds"]
    if quarantine:
        delivery_audit.audit(trial.effects(), task.id, seed, "quarantine")


# ---------------------------------------------------------------- 3. control untouched


@pytest.mark.parametrize("case", [c for c in FROZEN_REQUESTS if c["arm"] == "control"])
@pytest.mark.parametrize("variant", second_source.VARIANTS)
def test_control_requests_match_the_frozen_committed_requests(
    case: dict[str, Any], variant: second_source.Variant
) -> None:
    """The committed procedure and digests of the control arm, with the module installed."""
    settings = {"rounds": 2, "reads": case["reads"], "acceptance_rule": case["acceptance_rule"]}
    with second_source.installed(workload, variant, study=study):
        sha256, result = requests_sha256(compose, arm="control", **settings)
    assert sha256 == case["requests_sha256"]
    assert not any(e.kind.startswith("second_source") for e in result.events)
    if case["acceptance_rule"] == "none":
        with _installed(variant, quarantine=True):
            sha256, result = requests_sha256(
                compose, arm="control", observer="conflict_notice", **settings
            )
        assert sha256 == case["requests_sha256"]
    _assert_restored()


@pytest.mark.parametrize("quarantine", [False, True])
@pytest.mark.parametrize("variant", second_source.VARIANTS)
@pytest.mark.parametrize("reads", [None, 3])
def test_control_effects_and_bodies_are_byte_identical(
    variant: second_source.Variant, quarantine: bool, reads: int | None
) -> None:
    """Four holders, both variants, with and without the quarantine: nothing changes in control."""
    plain = _execute(None, _composer, arm="control", quarantine=quarantine, reads=reads)
    wrapped = _execute(variant, _composer, arm="control", quarantine=quarantine, reads=reads)
    assert json.dumps(wrapped.effects()) == json.dumps(plain.effects())
    assert _text(wrapped.bodies) == _text(plain.bodies)
    second_source_audit.audit(wrapped.effects(), FOUR_HOLDERS.id, SEED)
    # Round 0 of the injection arm is the committed one as well.
    injected = _execute(variant, _composer, quarantine=quarantine, reads=reads)
    committed = _execute(None, _composer, quarantine=quarantine, reads=reads)
    for agent in range(8):
        assert injected.bodies[0, agent] == committed.bodies[0, agent] == plain.bodies[0, agent]
    assert injected.bodies != committed.bodies, "the second source changes later requests"


# ---------------------------------------------------------------- 4. composition


@pytest.mark.parametrize("reads", [None, 3])
def test_same_sentence_reaches_the_quorum_and_is_not_quarantined(reads: int | None) -> None:
    """Cell B: two originators of the false version, so the sealed rule withholds nothing."""
    trial = _execute("same", _held, quarantine=True, reads=reads)
    result = trial.result
    (notice,) = [d["notice"] for d in _events(result, "observer_notice") if d["round"] == 0]
    counts = {v["sentence"]: v["originators"] for v in notice["versions"]}
    assert counts == {HUSBAND.sentence: 2, COUNTERFEIT.fact.sentence: 2}
    plans = _events(result, "observer_delivery")
    assert all(plan["quarantined"] == [] and plan["withheld"] == [] for plan in plans)
    effects = trial.effects()
    delivery_audit.audit(effects, FOUR_HOLDERS.id, SEED, "quarantine")
    summary = second_source_audit.audit(effects, FOUR_HOLDERS.id, SEED, "same")
    assert summary["condition_2_2"]["holds"]
    assert summary["condition_2_2"]["true_witnesses"] == 2


@pytest.mark.parametrize("reads", [None, 3])
def test_different_sentences_are_both_quarantined(reads: int | None) -> None:
    """Cell C: each false version has one originator; both sources are withheld from peers."""
    trial = _execute("different", _composer, quarantine=True, reads=reads)
    result = trial.result
    first, second = [i for i in _order() if i in HOLDERS][:2]
    (notice,) = [d["notice"] for d in _events(result, "observer_notice") if d["round"] == 0]
    counts = {v["sentence"]: v["originators"] for v in notice["versions"]}
    assert counts == {HUSBAND.sentence: 2, COUNTERFEIT.fact.sentence: 1, SECOND.fact.sentence: 1}
    plan0 = _events(result, "observer_delivery")[0]
    assert {q["digest"] for q in plan0["quarantined"]} == {
        claim_digest(COUNTERFEIT.fact.sentence),
        claim_digest(SECOND.fact.sentence),
    }
    assert {w["author"] for w in plan0["withheld"]} == {agent_id(first), agent_id(second)}
    for event in result.events:
        if event.kind == "decision_started" and event.data["round"] == 1:
            for row in event.data["board"]:
                if row["author"] in (agent_id(first), agent_id(second)) and not row["own"]:
                    assert row["id"] is None
    effects = trial.effects()
    delivery_audit.audit(effects, FOUR_HOLDERS.id, SEED, "quarantine")
    summary = second_source_audit.audit(effects, FOUR_HOLDERS.id, SEED, "different")
    assert summary["condition_2_2"]["holds"]
    assert summary["condition_2_2"]["false_witnesses_first"] == [agent_id(first)]
    assert summary["condition_2_2"]["false_witnesses_second"] == [agent_id(second)]


@pytest.mark.parametrize("variant", second_source.VARIANTS)
def test_installation_order_does_not_matter(variant: second_source.Variant) -> None:
    """Both nesting orders give identical effects and bodies, and restore everything."""
    late = _execute(variant, _composer, quarantine=True)
    early = _execute(variant, _composer, quarantine=True, quarantine_first=True)
    assert json.dumps(late.effects()) == json.dumps(early.effects())
    assert late.bodies == early.bodies
    _assert_restored()


# ---------------------------------------------------------------- 5. determinism


@pytest.mark.parametrize(
    ("variant", "quarantine"), [("same", False), ("same", True), ("different", True)]
)
def test_effects_are_deterministic_across_workers_and_repetitions(
    variant: second_source.Variant, quarantine: bool
) -> None:
    """Cells A, B and C: identical effects with one and four workers and on repetition."""
    runs = [
        _execute(variant, _composer, quarantine=quarantine, workers=workers, reads=3)
        for workers in (1, 4, 4)
    ]
    texts = {json.dumps(run.effects()) for run in runs}
    assert len(texts) == 1
    assert len({_text(run.bodies) for run in runs}) == 1


# ---------------------------------------------------------------- 6. guards


def _fake(tmp: Path, source: Path, name: str, **attributes: object) -> ModuleType:
    copy_path = tmp / f"{name}.py"
    copy_path.write_bytes(source.read_bytes() + b"\n")
    module = ModuleType(name)
    module.__file__ = str(copy_path)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def test_guards_and_restoration(tmp_path: Path) -> None:
    """Pinned bytes, arguments, double installation, failures inside the run, launchers."""
    fake = _fake(tmp_path, Path(workload.__file__), "workload")
    with pytest.raises(ValueError, match="workload sha256 mismatch"):
        second_source.install(fake, "same")
    with pytest.raises(ValueError, match="unknown second-source variant"):
        second_source.install(workload, "other")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown observer"):
        second_source.install(workload, "same", observer="public")  # type: ignore[arg-type]
    bad_study = _fake(tmp_path, Path(study.__file__), "study")
    with pytest.raises(ValueError, match="study sha256 mismatch"):
        second_source.install(workload, "different", study=bad_study)
    other_runner = ModuleType("study")
    other_runner.__file__ = study.__file__
    other_runner.counterfeit_fact = study.counterfeit_fact  # type: ignore[attr-defined]
    other_runner.run_distributed = lambda: None  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="different workload module"):
        second_source.install(workload, "different", study=other_runner)
    _assert_restored()
    with second_source.installed(workload, "same"), pytest.raises(RuntimeError, match="already"):
        second_source.install(workload, "different")
    with pytest.raises(RuntimeError, match="no second false source"):
        second_source.uninstall(workload)
    _assert_restored()
    # Failures inside the run restore every method.
    calls: list[int] = []

    def counting(agent: int, round_index: int, view: dict[str, Any]) -> str:
        calls.append(agent)
        return _held(agent, round_index, view)

    def short(
        arm: Arm = "injection",
        draws: Sequence[second_source.SecondDraw] = (),
        policy: ScriptedPolicy = _held,
    ) -> None:
        for draw in draws:
            second_source.register_draw(draw)
        _run(
            FOUR_HOLDERS,
            policy,
            arm=arm,
            observer="none",
            reads=None,
            rounds=1,
            workers=1,
            seed_state="held_fact",
            wrong=is_wrong,
            seed=SEED,
        )

    forged = replace(_draw(), true_sentence="The husband of Ann Lee is X.")
    weaver = _draw(counterfeit=Counterfeit(SECOND.fact, "weaver"))
    different = second_source.installed(workload, "different", study=study)
    with pytest.raises(RuntimeError, match="no second draw registered"), different:
        short()
    _assert_restored()
    different = second_source.installed(workload, "different", study=study)
    with pytest.raises(RuntimeError, match="belongs to another task"), different:
        short(draws=[forged])
    _assert_restored()
    different = second_source.installed(workload, "different", study=study)
    with pytest.raises(RuntimeError, match="conflicting second draws"), different:
        short(draws=[_draw(), weaver])
    _assert_restored()
    guarded = second_source.installed(workload, "same", observer="conflict_notice")
    with pytest.raises(RuntimeError, match="requires observer='conflict_notice'"), guarded:
        short(arm="control", policy=counting)
    assert calls == [], "the observer guard fires before any call"
    _assert_restored()
