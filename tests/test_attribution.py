"""Protect exact attribution metrics and separation of reference labels."""

from dataclasses import replace

from evaluation.attribution import AttributionCase, Step, make_request, score, select_pilot


def case(ident: str = "x", stratum: str = "Algorithm-Generated") -> AttributionCase:
    return AttributionCase(
        ident,
        ident,
        stratum,
        "What is the result?",
        tuple(Step("agent", "agent", "Do work.") for _ in range(12)),
        "agent",
        1,
        "abc",
    )


def test_integer_step_equality_and_no_substring_agent_match() -> None:
    scores = score(case(), {"agent": "agent_suffix", "step": 10})
    assert not scores["agent_correct"]
    assert not scores["step_correct"]
    assert score(case(), {"agent": "agent", "step": 1})["joint_correct"]
    assert not score(case(), {"agent": "agent", "step": True})["valid"]


def test_reference_changes_do_not_change_the_judge_request() -> None:
    original = case()
    altered = replace(original, agent="withheld-agent", step=9)
    assert (
        make_request(original, "gpt-6-astra").body() == make_request(altered, "gpt-6-astra").body()
    )


def test_selection_keeps_question_groups_unique_and_rejects_inconsistent_labels() -> None:
    cases = (
        case("shared"),
        case("unique-algorithm"),
        case("shared", "Hand-Crafted"),
        case("unique-hand", "Hand-Crafted"),
        replace(case("inconsistent"), agent="not-the-speaker"),
    )
    selected = select_pilot(cases, per_stratum=1)
    assert len({c.group for c in selected}) == 2
    assert {c.stratum for c in selected} == {"Algorithm-Generated", "Hand-Crafted"}
    assert all(c.consistent for c in selected)
