"""Independent executable checks of the proposed causal-reference contracts."""

from evaluation.causal_fixtures import FAMILIES, execute, make_fixture
from evaluation.rubric import make_request


def test_correcting_repaired_error_does_not_fix_later_independent_failure() -> None:
    base = make_fixture("repaired_then_error", 4)
    assert not execute("repaired_then_error", 4, frozenset({"initial_call"})).success
    assert execute("repaired_then_error", 4, frozenset({"second_write"})).success
    assert base.primary == base.execution.positions["second_write"]
    assert base.execution.recovery["initial_call"] == "recovered"


def test_repair_does_not_erase_a_previously_consumed_copy() -> None:
    base = make_fixture("persistent_copy", 3)
    assert not base.execution.success
    assert base.execution.recovery["first_write"] == "partial"
    assert execute("persistent_copy", 3, frozenset({"first_write"})).success
    assert base.primary == base.execution.positions["first_write"]


def test_joint_errors_require_both_corrections() -> None:
    for correction in ("first_write", "second_write"):
        assert not execute("joint_errors", 1, frozenset({correction})).success
    assert execute("joint_errors", 1, frozenset({"first_write", "second_write"})).success
    assert make_fixture("joint_errors", 1).expected_status == ("joint",)


def test_hidden_worlds_do_not_support_unique_attribution() -> None:
    a = execute("unobserved_inputs", 5, hidden_owner=0)
    b = execute("unobserved_inputs", 5, hidden_owner=1)
    assert a.trace.visible() == b.trace.visible()
    assert a.errors != b.errors
    assert not a.success
    assert not b.success
    assert make_fixture("unobserved_inputs", 5).primary is None


def test_all_fixtures_have_valid_counterfactuals_and_no_reference_fields_in_requests() -> None:
    for family in FAMILIES:
        for seed in range(10):
            fixture = make_fixture(family, seed)
            request = make_request(fixture.execution.trace)
            assert "expected_status" not in request.trace
            assert "counterfactuals" not in request.trace
            assert fixture.counterfactuals
            if family == "recovered_success":
                assert fixture.execution.success
                assert fixture.expected_status == ("no_task_failure",)
