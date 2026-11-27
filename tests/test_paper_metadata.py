"""Primary-source metadata verification rejects unrelated and incomplete pages."""

import importlib.util
import sys
from io import BytesIO
from pathlib import Path
from urllib.request import Request

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_papers.py"
spec = importlib.util.spec_from_file_location("fetch_papers", SCRIPT)
assert spec is not None
assert spec.loader is not None
fetch_papers = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = fetch_papers
spec.loader.exec_module(fetch_papers)

PAGE = """<html><head>
<meta content="Who&amp;When: A title" name="citation_title">
<meta name="citation_arxiv_id" content="2607.09996">
<meta property="og:url" content="https://arxiv.org/abs/2607.09996v2">
</head><body>This body is not metadata.</body></html>"""


def test_abstract_metadata_decodes_entities_and_verifies_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[str] = []

    def open_page(request: Request, *, timeout: float) -> BytesIO:
        requests.append(request.full_url)
        return BytesIO(PAGE.encode())

    monkeypatch.setattr(fetch_papers.urllib.request, "urlopen", open_page)
    assert fetch_papers.abstract_record("2607.09996") == ("2607.09996v2", "Who&When: A title")
    assert requests == ["https://arxiv.org/abs/2607.09996"]


@pytest.mark.parametrize(
    "page",
    [
        "<html><title>Temporarily unavailable</title></html>",
        PAGE.replace('name="citation_title"', 'name="unrelated"'),
        PAGE.replace('content="2607.09996"', 'content="2607.09997"'),
        PAGE.replace("2607.09996v2", "2607.09997v2"),
        PAGE.replace("2607.09996v2", "2607.09996"),
        PAGE.replace("https://arxiv.org/abs/", "https://example.org/abs/"),
    ],
)
def test_abstract_metadata_rejects_invalid_page(monkeypatch: pytest.MonkeyPatch, page: str) -> None:
    def open_page(request: Request, *, timeout: float) -> BytesIO:
        return BytesIO(page.encode())

    monkeypatch.setattr(fetch_papers.urllib.request, "urlopen", open_page)
    with pytest.raises(ValueError, match="incomplete or mismatched"):
        fetch_papers.abstract_record("2607.09996")


def test_abstract_requests_are_deduplicated_and_spaced(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str | float] = []

    def record(identifier: str) -> tuple[str, str]:
        events.append(identifier)
        return identifier + "v1", "A title"

    monkeypatch.setattr(fetch_papers, "abstract_record", record)
    monkeypatch.setattr(fetch_papers.time, "sleep", lambda seconds: events.append(seconds))
    records = fetch_papers.arxiv_records(
        ["2607.09996", "2607.09996", "2608.14680"], metadata_source="abstract"
    )
    assert list(records) == ["2607.09996", "2608.14680"]
    assert events == ["2607.09996", 3, "2608.14680"]
