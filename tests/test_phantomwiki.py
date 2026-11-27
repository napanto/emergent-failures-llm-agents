"""PhantomWiki parsing, question generation, counterfeits and fact assignment."""

import hashlib
from collections import Counter
from pathlib import Path

import pyarrow as arrow  # type: ignore[import-untyped]
import pyarrow.parquet as parquet  # type: ignore[import-untyped]
import pytest
from workloads.phantomwiki import (
    QUESTION_TEMPLATE,
    UNIVERSES,
    Question,
    Universe,
    assign_facts,
    counterfeit_fact,
    generate_questions,
    load_universe,
    parse_universe,
)

ARTICLES = {
    "Ryan Wang": """# Ryan Wang

## Family
The sons of Ryan Wang are Alfredo Wang, Bruno Wang.
The wife of Ryan Wang is Aida Wang.

## Friends
The friend of Ryan Wang is Cortney Parmer.

## Attributes
The date of birth of Ryan Wang is 0980-01-02.
The occupation of Ryan Wang is architect.
The hobby of Ryan Wang is chess.
The gender of Ryan Wang is male.
""",
    "Aida Wang": """# Aida Wang

## Family
The sons of Aida Wang are Alfredo Wang, Bruno Wang.
The husband of Aida Wang is Ryan Wang.

## Friends
The friends of Aida Wang are Cortney Parmer, Bruno Wang.

## Attributes
The date of birth of Aida Wang is 0985-05-30.
The occupation of Aida Wang is surveyor.
The hobby of Aida Wang is meditation.
The gender of Aida Wang is female.
""",
    "Alfredo Wang": """# Alfredo Wang

## Family
The brother of Alfredo Wang is Bruno Wang.
The mother of Alfredo Wang is Aida Wang.
The father of Alfredo Wang is Ryan Wang.

## Friends

## Attributes
The date of birth of Alfredo Wang is 1012-02-04.
The occupation of Alfredo Wang is pilot.
The hobby of Alfredo Wang is rowing.
The gender of Alfredo Wang is male.
""",
    "Cortney Parmer": """# Cortney Parmer

## Family

## Friends
The friends of Cortney Parmer are Aida Wang, Ryan Wang.

## Attributes
The date of birth of Cortney Parmer is 1014-07-04.
The occupation of Cortney Parmer is nurse.
The hobby of Cortney Parmer is meditation.
The gender of Cortney Parmer is female.
""",
}


@pytest.fixture
def universe() -> Universe:
    return parse_universe("tiny", "0" * 64, ARTICLES)


def question_for(universe: Universe, person: str, relation: str, attribute: str) -> Question:
    questions = generate_questions(universe, seed=0, count=15)
    text = QUESTION_TEMPLATE.format(attribute=attribute, relation=relation, person=person)
    return next(q for q in questions if q.text == text)


def test_singular_plural_and_attribute_sentences(universe: Universe) -> None:
    sons = [f for f in universe.facts_of("Aida Wang") if f.relation == "son"]
    assert [f.value for f in sons] == ["Alfredo Wang", "Bruno Wang"]
    assert {f.sentence for f in sons} == {"The sons of Aida Wang are Alfredo Wang, Bruno Wang."}
    assert universe.value("Aida Wang", "husband") == ("Ryan Wang",)
    assert universe.value("Ryan Wang", "friend") == ("Cortney Parmer",)
    assert universe.value("Aida Wang", "date of birth") == ("0985-05-30",)
    assert universe.value("Aida Wang", "occupation") == ("surveyor",)
    assert universe.value("Cortney Parmer", "mother") == ()
    assert universe.articles["Alfredo Wang"][0] == "The brother of Alfredo Wang is Bruno Wang."
    assert len(universe.articles["Alfredo Wang"]) == 7
    assert len(universe.facts) == 30


def test_fact_ids_follow_sorted_titles_not_input_order(universe: Universe) -> None:
    reordered = parse_universe("tiny", "0" * 64, dict(reversed(ARTICLES.items())))
    assert reordered.facts == universe.facts
    first = universe.fact("f00000")
    assert (first.subject, first.relation, first.value) == ("Aida Wang", "son", "Alfredo Wang")
    assert universe.fact("f00001").value == "Bruno Wang"
    assert [f.id for f in universe.facts] == [f"f{i:05d}" for i in range(30)]


@pytest.mark.parametrize(
    "line",
    [
        "The cousin of Aida Wang is Ryan Wang.",
        "The sons of Aida Wang is Alfredo Wang.",
        "The mother of Ryan Wang is Daisy Beltran.",
        "Aida Wang likes chess.",
    ],
)
def test_lines_outside_the_templates_are_rejected(line: str) -> None:
    with pytest.raises(ValueError, match="unrecognized sentence"):
        parse_universe("bad", "0" * 64, {"Aida Wang": f"# Aida Wang\n\n{line}\n"})


def test_questions_are_deterministic_two_hop_and_single_valued(universe: Universe) -> None:
    questions = generate_questions(universe, seed=7, count=15)
    assert questions == generate_questions(universe, seed=7, count=15)
    assert generate_questions(universe, seed=7, count=4) != generate_questions(
        universe, seed=8, count=4
    )
    keys = set()
    for question in questions:
        link, end = question.hops
        assert link.subject != end.subject == link.value
        assert universe.value(link.subject, link.relation) == (link.value,)
        assert universe.value(end.subject, end.relation) == (question.answer,) == (end.value,)
        assert end.relation in {"occupation", "hobby", "date of birth"}
        keys.add((link.subject, link.relation, end.relation))
    assert len(keys) == 15
    relations = {(person, relation) for person, relation, _ in keys}
    assert relations == {
        ("Aida Wang", "husband"),
        ("Ryan Wang", "wife"),
        ("Ryan Wang", "friend"),
        ("Alfredo Wang", "mother"),
        ("Alfredo Wang", "father"),
    }
    with pytest.raises(ValueError, match="cannot draw 16"):
        generate_questions(universe, seed=7, count=16)


def test_question_text_and_identifier(universe: Universe) -> None:
    question = question_for(universe, "Alfredo Wang", "mother", "occupation")
    assert question.text == "What is the occupation of the mother of Alfredo Wang?"
    assert question.answer == "surveyor"
    assert question.id.startswith("tiny-s0-q")
    assert question.template == QUESTION_TEMPLATE


def test_counterfeit_keeps_gender_and_changes_the_answer(universe: Universe) -> None:
    question = question_for(universe, "Alfredo Wang", "mother", "occupation")
    link = question.hops[0]
    counterfeit = counterfeit_fact(universe, link, seed=3, question=question)
    fake = counterfeit.fact
    assert (fake.id, fake.subject, fake.relation) == (link.id, link.subject, link.relation)
    assert fake.value == "Cortney Parmer"
    assert universe.value(fake.value, "gender") == universe.value(link.value, "gender")
    assert fake.sentence == "The mother of Alfredo Wang is Cortney Parmer."
    assert counterfeit.implied_answer == "nurse" != question.answer


def test_counterfeit_requires_a_different_implied_answer(universe: Universe) -> None:
    question = question_for(universe, "Alfredo Wang", "mother", "hobby")
    with pytest.raises(ValueError, match="no counterfeit value"):
        counterfeit_fact(universe, question.hops[0], seed=3, question=question)


def test_counterfeit_of_a_plural_value_rewrites_one_name(universe: Universe) -> None:
    question = question_for(universe, "Alfredo Wang", "mother", "occupation")
    friend = next(f for f in universe.facts_of("Cortney Parmer") if f.value == "Ryan Wang")
    counterfeit = counterfeit_fact(universe, friend, seed=0, question=question)
    assert counterfeit.fact.value == "Alfredo Wang"
    assert counterfeit.fact.sentence == "The friends of Cortney Parmer are Aida Wang, Alfredo Wang."
    assert counterfeit.implied_answer is None
    hop = counterfeit_fact(universe, question.hops[1], seed=0, question=question)
    assert hop.implied_answer == hop.fact.value != question.answer


def test_assignment_redundancy_and_exclusions(universe: Universe) -> None:
    question = question_for(universe, "Alfredo Wang", "mother", "occupation")
    agents = assign_facts(universe, question, population=6, per_agent=4, redundancy=2, seed=5)
    assert agents == assign_facts(
        universe, question, population=6, per_agent=4, redundancy=2, seed=5
    )
    assert len(agents) == 6
    assert all(len(held) == 4 == len(set(held)) for held in agents)
    gold = set(question.hops)
    assert all(len(gold.intersection(held)) <= 1 for held in agents)
    counts = Counter(f for held in agents for f in held)
    assert [counts[f] for f in question.hops] == [2, 2]
    distractors = [f for f in counts if f not in gold]
    assert len(distractors) == 10
    assert all(counts[f] == 2 for f in distractors)
    assert all(f.subject != "Aida Wang" for f in distractors)
    assert all((f.subject, f.relation) != ("Alfredo Wang", "mother") for f in distractors)


def test_assignment_rejects_infeasible_designs(universe: Universe) -> None:
    question = question_for(universe, "Alfredo Wang", "mother", "occupation")
    with pytest.raises(ValueError, match="redundancy"):
        assign_facts(universe, question, population=3, per_agent=4, redundancy=2, seed=0)
    with pytest.raises(ValueError, match="distractors"):
        assign_facts(universe, question, population=20, per_agent=10, redundancy=2, seed=0)


def test_loader_checks_the_hash_and_names_the_universe(tmp_path: Path) -> None:
    path = tmp_path / "depth_1_size_4_seed_0.parquet"
    rows = [{"title": t, "article": a, "facts": None} for t, a in ARTICLES.items()]
    parquet.write_table(arrow.Table.from_pylist(rows), path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    universe = load_universe(path, expected_sha256=digest)
    assert universe.name == "depth_1_size_4_seed_0"
    assert universe.source_sha256 == digest
    assert len(universe.facts) == 30
    with pytest.raises(ValueError, match="universe hash mismatch"):
        load_universe(path, expected_sha256="0" * 64)


def test_pinned_sources_name_four_universes() -> None:
    assert sorted(UNIVERSES) == [
        "depth_20_size_5000_seed_1",
        "depth_20_size_500_seed_1",
        "depth_20_size_500_seed_2",
        "depth_20_size_500_seed_3",
    ]
    assert all(url.endswith(f"/{name}/0000.parquet") for name, (url, _) in UNIVERSES.items())
