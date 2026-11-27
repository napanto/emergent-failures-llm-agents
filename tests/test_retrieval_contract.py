"""Exact-title access must not disappear behind equal-overlap distractors."""

from workloads.corpus import Document
from workloads.research import search_documents


def test_exact_title_outranks_species_pages_without_using_answer_labels() -> None:
    documents = (
        Document("Styrax one", ("Styrax is a flowering plant.",)),
        Document("Styrax two", ("Styrax is a flowering plant.",)),
        Document("Styrax three", ("Styrax is a flowering plant.",)),
        Document("Styrax", ("", "Styrax is a genus with many species.")),
    )
    legacy = search_documents(documents, "Styrax")
    exact = search_documents(documents, "  STYRAX  ", exact_titles=True)
    assert "Styrax" not in {d["title"] for d in legacy}
    assert exact[0]["title"] == "Styrax"
    assert exact[0]["sentences"] == [
        {"sentence": 0, "text": ""},
        {"sentence": 1, "text": "Styrax is a genus with many species."},
    ]
    assert len(exact) == 3


def test_non_title_queries_preserve_the_existing_overlap_ranking() -> None:
    documents = (Document("Alpha", ("Apples and pears.",)), Document("Beta", ("Pears.",)))
    assert search_documents(documents, "pears", exact_titles=True) == search_documents(
        documents, "pears"
    )
