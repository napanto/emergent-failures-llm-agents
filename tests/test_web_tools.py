"""The local tools of the web-research team: parts, BM25 search, reading, Python."""

import pytest
from workloads import web_tools as tools


def pages() -> list[tools.Page]:
    long_text = "alpha " * 400  # 2,400 characters: two parts
    return [
        tools.Page(id="D02", text="Beta gamma. The capital of Freedonia is Fredville.", title="B"),
        tools.Page(id="D01", text=long_text, title="A", date="2026-01-01", url="https://a.example"),
        tools.Page.from_mapping({"id": "D03", "text": None, "title": None}),
    ]


def test_words_fold_case_and_diacritics() -> None:
    assert tools.words("Café_Déjà vu, 2026!") == ["cafe", "deja", "vu", "2026"]


def test_parts_are_1500_character_windows() -> None:
    index = tools.DocIndex(pages())
    assert index.ids == ["D01", "D02", "D03"]
    assert index.n_parts("D01") == 2
    assert index.n_parts("D03") == 1
    assert len(index.part_text[("D01", 1)]) == tools.PART_CHARS
    assert len(index.part_text[("D01", 2)]) == 900


def test_search_ranks_matching_parts_and_reports_no_match() -> None:
    index = tools.DocIndex(pages())
    result = index.search("capital of Freedonia")
    assert result.startswith("[D02, part 1 of 1] B | no date | \n")
    assert "Fredville" in result
    assert index.search("zeta") == tools.NO_MATCH
    scored = index.score("alpha")
    assert [(p, k) for _, p, k in scored] == [("D01", 1), ("D01", 2)]


def test_read_returns_up_to_three_parts_or_a_fixed_message() -> None:
    index = tools.DocIndex(pages())
    text = index.read("d01", 1)
    assert text.count("[D01, part") == 2
    assert index.read("D01", "2").startswith(
        "[D01, part 2 of 2] A | 2026-01-01 | https://a.example"
    )
    assert index.read("D09", 1) == tools.NO_SUCH
    assert index.read("D01", 3) == tools.NO_SUCH
    assert index.read("D01", "x") == tools.NO_SUCH
    assert index.read("D01", None) == tools.NO_SUCH


@pytest.mark.parametrize(
    ("code", "expected"),
    [("print(6 * 7)", "[exit code 0]\nSTDOUT:\n42\n"), ("raise SystemExit(3)", "[exit code 3]")],
)
def test_run_code_reports_status_and_output(code: str, expected: str) -> None:
    assert tools.run_code(code).startswith(expected)


def test_run_code_cuts_long_output() -> None:
    assert len(tools.run_code("print('x' * 10000)")) == tools.CODE_OUTPUT_CHARS
