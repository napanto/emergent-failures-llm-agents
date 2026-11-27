import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_commit_msg.py"
spec = importlib.util.spec_from_file_location("check_commit_msg", SCRIPT)
assert spec is not None
assert spec.loader is not None
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


def violations(text: str) -> list[str]:
    return list(policy.check(policy.message_lines(text)))


def test_conventional_message_with_allowed_footer_passes() -> None:
    text = "feat(graph): add causal edge builder\n\nExplains why.\n\nRefs: e001\nCloses: 3\n"
    assert violations(text) == []


def test_wrapped_prose_starting_with_word_and_colon_is_not_a_trailer() -> None:
    text = (
        "chore(repo): initialise project skeleton\n\n"
        "A policy enforced as a\n"
        "commit: hook, with tests.\n"
    )
    assert violations(text) == []


def test_forbidden_trailer_in_footer_is_rejected() -> None:
    text = "feat(graph): add builder\n\nBody.\n\nCo-Authored-By: Someone <s@example.org>\n"
    assert any("Co-Authored-By" in v for v in violations(text))


def test_hyphenated_trailer_anywhere_in_body_is_rejected() -> None:
    text = "feat(graph): add builder\n\nSigned-off-by: Someone\n\nMore prose follows.\n"
    assert any("Signed-off-by" in v for v in violations(text))


def test_subject_format_is_enforced() -> None:
    assert len(violations("Fix stuff.\n")) == 2
    assert violations("feat: " + "x" * 80 + "\n") == ["subject exceeds 72 characters"]
    assert violations("wip: thing\n")


def test_non_ascii_is_rejected() -> None:
    assert any("non-ASCII" in v for v in violations("docs: add résumé\n"))


def test_second_line_must_be_blank() -> None:
    assert violations("docs: add notes\nno blank line\n") == ["second line must be blank"]


def test_merge_and_revert_subjects_are_exempt() -> None:
    assert violations("Merge branch 'feature'\n") == []
    assert violations('Revert "feat: thing"\n') == []


def test_comment_lines_and_scissors_are_ignored() -> None:
    scissors = "# ------------------------ >8 ------------------------"
    text = f"docs: add notes\n# comment\n\nBody.\n{scissors}\ndiff\n"
    assert violations(text) == []
