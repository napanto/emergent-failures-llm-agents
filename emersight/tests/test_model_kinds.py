from emersight.model import Attr, SpanKind
from emersight.model.kinds import NAMESPACE


def test_span_kinds_are_unique_dotted_names() -> None:
    names = [kind.value for kind in SpanKind]
    assert len(names) == len(set(names))
    assert all(name.count(".") == 1 for name in names)
    assert all(name == name.lower() for name in names)


def test_attribute_keys_live_under_the_project_namespace() -> None:
    keys = [value for name, value in vars(Attr).items() if name.isupper()]
    assert keys
    assert all(key.startswith(f"{NAMESPACE}.") for key in keys)
    assert len(keys) == len(set(keys))
