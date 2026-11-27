import emersight


def test_version_is_exposed() -> None:
    assert isinstance(emersight.__version__, str)
    assert emersight.__version__
