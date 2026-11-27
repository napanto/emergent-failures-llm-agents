"""Information loss is established by equality of inputs with different effect references."""

import pytest
from emersight.model import Signal
from evaluation.observation_witnesses import message_origin, observe, stale_value


@pytest.mark.parametrize("seed", range(12))
def test_changed_values_are_indistinguishable_without_value_information(seed: int) -> None:
    good, bad = stale_value(seed, 0), stale_value(seed, 1)
    assert good.reference is False
    assert bad.reference is True
    assert observe(good.records) != observe(bad.records)
    assert observe(good.records, (Signal.DIGESTS,)) == observe(bad.records, (Signal.DIGESTS,))
    assert observe(good.records, (Signal.MEMORY,)) == observe(bad.records, (Signal.MEMORY,))


@pytest.mark.parametrize("seed", range(12))
def test_equal_messages_do_not_reveal_which_one_was_consumed(seed: int) -> None:
    first, second = message_origin(seed, 0), message_origin(seed, 1)
    assert first.reference == "producer-a"
    assert second.reference == "producer-b"
    assert observe(first.records) != observe(second.records)
    assert observe(first.records, (Signal.CAUSAL,)) == observe(second.records, (Signal.CAUSAL,))
    assert first.effects[-1]["id"] != second.effects[-1]["id"]
