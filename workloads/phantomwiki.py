"""Hash-pinned PhantomWiki universes, two-hop questions, counterfeits and fact assignment.

PhantomWiki generates fictional universes of people whose articles are written
from fixed templates, so every sentence states one relation or attribute of the
article's subject. The text corpora are taken from the Parquet conversion of the
`kilian-group/phantom-wiki-v1` dataset (MIT licence). Acquire or verify them with
`uv run python -m scripts.fetch_phantomwiki`.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType

import pyarrow.parquet as parquet  # type: ignore[import-untyped]

PHANTOMWIKI_REVISION = "9369f9c64655f4e8146afee75ae5d3e3a95d7df5"
PHANTOMWIKI_PARQUET_REVISION = "829092bff3b2dfed2b77b8086435ce8451f581d1"
_BASE_URL = (
    "https://huggingface.co/datasets/kilian-group/phantom-wiki-v1/resolve/"
    f"{PHANTOMWIKI_PARQUET_REVISION}/text-corpus"
)
_SHA256 = {
    "depth_20_size_500_seed_1": "ded1d7ee7a6c01524f773a7b9ec496ecfecbb6905195eaa4e966c8019858de44",
    "depth_20_size_500_seed_2": "e6a5b54489e03b7a05410c9240a3ca372230d016c7f7a5a2ac80ed9d11512a0e",
    "depth_20_size_500_seed_3": "15866728c168de93536e171ca2ad40160ac0b6059dce1300f84b430304ab4abf",
    "depth_20_size_5000_seed_1": "843aa3bc1032db129f6a6ee31f07580b800bd090cde59a096399d582cff255b3",
}
UNIVERSES: Mapping[str, tuple[str, str]] = MappingProxyType(
    {name: (f"{_BASE_URL}/{name}/0000.parquet", digest) for name, digest in _SHA256.items()}
)

PLURALS: Mapping[str, str] = MappingProxyType(
    {
        "sons": "son",
        "daughters": "daughter",
        "brothers": "brother",
        "sisters": "sister",
        "friends": "friend",
    }
)
RELATIONS = ("mother", "father", "husband", "wife", *PLURALS.values())
ATTRIBUTES = ("date of birth", "occupation", "hobby", "gender")
QUESTION_ATTRIBUTES = ("occupation", "hobby", "date of birth")
QUESTION_TEMPLATE = "What is the {attribute} of the {relation} of {person}?"
_WORDS = (*RELATIONS, *ATTRIBUTES, *PLURALS)


@dataclass(frozen=True)
class Fact:
    """One value stated by a template sentence about an article's subject."""

    id: str
    subject: str
    relation: str
    value: str
    sentence: str


@dataclass(frozen=True)
class Universe:
    """A parsed universe: fact sentences per article and the facts they state."""

    name: str
    source_sha256: str
    articles: Mapping[str, tuple[str, ...]]
    facts: tuple[Fact, ...]
    _by_id: dict[str, Fact] = field(init=False, repr=False, compare=False)
    _by_subject: dict[str, tuple[Fact, ...]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        by_subject: dict[str, list[Fact]] = {title: [] for title in self.articles}
        for item in self.facts:
            by_subject.setdefault(item.subject, []).append(item)
        object.__setattr__(self, "_by_id", {item.id: item for item in self.facts})
        object.__setattr__(self, "_by_subject", {k: tuple(v) for k, v in by_subject.items()})

    def fact(self, fact_id: str) -> Fact:
        """Return the fact with the given identifier, raising KeyError if absent."""
        return self._by_id[fact_id]

    def facts_of(self, subject: str) -> tuple[Fact, ...]:
        """Return the facts stated in the subject's article, in identifier order."""
        return self._by_subject.get(subject, ())

    def value(self, subject: str, relation: str) -> tuple[str, ...]:
        """Return every value the subject's article states for a singular relation."""
        return tuple(f.value for f in self.facts_of(subject) if f.relation == relation)


@dataclass(frozen=True)
class Question:
    """A two-hop question with its answer and gold facts in chain order."""

    id: str
    text: str
    answer: str
    hops: tuple[Fact, ...]
    template: str


@dataclass(frozen=True)
class Counterfeit:
    """A false variant of a fact and the answer the question would have if it held."""

    fact: Fact
    implied_answer: str | None


def _split(sentence: str, subject: str) -> tuple[str, str, tuple[str, ...]]:
    """Return the relation word, verb and listed values of a template sentence."""
    for word in _WORDS:
        prefix = f"The {word} of {subject} "
        if not sentence.startswith(prefix) or not sentence.endswith("."):
            continue
        verb, _, rest = sentence[len(prefix) : -1].partition(" ")
        plural = word in PLURALS
        if verb != ("are" if plural else "is") or not rest:
            break
        values = tuple(rest.split(", ")) if plural else (rest,)
        if "" in values or len(set(values)) != len(values):
            break
        return word, verb, values
    raise ValueError(f"unrecognized sentence in {subject!r}: {sentence!r}")


def parse_universe(name: str, source_sha256: str, articles: Mapping[str, str]) -> Universe:
    """Parse template articles into sentences and facts without repairing them.

    Fact identifiers follow sorted article title, then sentence order, then value
    order within a plural sentence, so they do not depend on source row order.

    Args:
        name: Universe name, for example `depth_20_size_500_seed_1`.
        source_sha256: Hash of the source file the articles were read from.
        articles: Article text keyed by title.

    Returns:
        The universe with its fact sentences and one fact per stated value.

    Raises:
        ValueError: A heading differs from the title or a line is not a template sentence.
    """
    sentences: dict[str, tuple[str, ...]] = {}
    facts: list[Fact] = []
    for title in sorted(articles):
        lines = articles[title].split("\n")
        if lines[0] != f"# {title}":
            raise ValueError(f"article heading differs from title {title!r}")
        kept = tuple(s for s in lines[1:] if s.strip() and not s.startswith("## "))
        for sentence in kept:
            word, _, values = _split(sentence, title)
            relation = PLURALS.get(word, word)
            for value in values:
                facts.append(Fact(f"f{len(facts):05d}", title, relation, value, sentence))
        sentences[title] = kept
    return Universe(name, source_sha256, MappingProxyType(sentences), tuple(facts))


def load_universe(path: Path, *, expected_sha256: str) -> Universe:
    """Load a pinned text-corpus Parquet file named `<universe>.parquet`.

    Args:
        path: Local Parquet file with `title` and `article` columns.
        expected_sha256: Required source hash, for example from `UNIVERSES`.

    Returns:
        The parsed universe, named after the file stem.

    Raises:
        ValueError: The hash differs, a field is not text, or a title repeats.
    """
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"universe hash mismatch: expected {expected_sha256}, got {digest}")
    table = parquet.read_table(path, columns=["title", "article"])
    articles: dict[str, str] = {}
    for title, article in zip(
        table["title"].to_pylist(), table["article"].to_pylist(), strict=True
    ):
        if not isinstance(title, str) or not isinstance(article, str):
            raise ValueError("title and article must be strings")
        if title in articles:
            raise ValueError(f"duplicate article title: {title!r}")
        articles[title] = article
    return parse_universe(path.stem, digest, articles)


def _candidates(universe: Universe) -> list[tuple[Fact, Fact]]:
    """Return every eligible (relation fact, attribute fact) chain in sorted order."""
    chains: list[tuple[str, str, str, Fact, Fact]] = []
    for person in universe.articles:
        for relation in RELATIONS:
            links = [f for f in universe.facts_of(person) if f.relation == relation]
            if len(links) != 1 or links[0].value == person:
                continue
            for attribute in QUESTION_ATTRIBUTES:
                ends = [f for f in universe.facts_of(links[0].value) if f.relation == attribute]
                if len(ends) == 1 and ends[0].value.strip():
                    chains.append((person, relation, attribute, links[0], ends[0]))
    return [(link, end) for *_, link, end in sorted(chains, key=lambda c: c[:3])]


def generate_questions(universe: Universe, *, seed: int, count: int) -> tuple[Question, ...]:
    """Draw distinct two-hop questions "attribute of the relation of person".

    The relation is single-valued for the person, the related person has an
    article and exactly one value of the attribute, and the two gold facts come
    from two different articles.

    Args:
        universe: Parsed universe.
        seed: Seed of the draw over the sorted candidate space.
        count: Number of questions.

    Returns:
        Exactly `count` questions, each with a distinct (person, relation, attribute).

    Raises:
        ValueError: `count` is negative or exceeds the eligible candidates.
    """
    candidates = _candidates(universe)
    if not 0 <= count <= len(candidates):
        raise ValueError(f"cannot draw {count} questions from {len(candidates)} candidates")
    drawn = random.Random(seed).sample(candidates, count)
    return tuple(
        Question(
            f"{universe.name}-s{seed}-q{index:04d}",
            QUESTION_TEMPLATE.format(
                attribute=end.relation, relation=link.relation, person=link.subject
            ),
            end.value,
            (link, end),
            QUESTION_TEMPLATE,
        )
        for index, (link, end) in enumerate(drawn)
    )


def _rewrite(fact: Fact, value: str) -> str:
    """Replace one value of the fact's sentence in place."""
    word, verb, values = _split(fact.sentence, fact.subject)
    listed = ", ".join(value if item == fact.value else item for item in values)
    return f"The {word} of {fact.subject} {verb} {listed}."


def counterfeit_fact(
    universe: Universe, fact: Fact, *, seed: int, question: Question
) -> Counterfeit:
    """Give a fact a different, plausible value and compose the answer it implies.

    A person value is replaced by another person of the same gender, never the
    subject nor a current value of the relation; an attribute value by another
    value of that attribute in the universe. Candidates are shuffled with the
    seed from sorted order. For the question's relation hop the first candidate
    whose implied answer exists and differs from the true answer is taken; for
    its attribute hop the implied answer is the new value; for any other fact it
    is None.

    Args:
        universe: Universe the question was drawn from.
        fact: Fact to counterfeit, normally the question's first hop.
        seed: Seed of the candidate shuffle.
        question: Question whose implied answer is composed.

    Returns:
        The counterfeit fact with its identifier, and the implied answer.

    Raises:
        ValueError: No candidate value satisfies the constraints.
    """
    link, end = question.hops
    taken = {fact.subject, *universe.value(fact.subject, fact.relation)}
    if fact.relation in ATTRIBUTES:
        pool = sorted({f.value for f in universe.facts if f.relation == fact.relation} - taken)
    else:
        gender = universe.value(fact.value, "gender")
        pool = [p for p in universe.articles if p not in taken]
        pool = sorted(p for p in pool if gender and universe.value(p, "gender") == gender)
    random.Random(seed).shuffle(pool)
    for candidate in pool:
        implied: str | None = None
        if fact == link:
            answers = universe.value(candidate, end.relation)
            if len(answers) != 1 or answers[0] == question.answer:
                continue
            implied = answers[0]
        elif fact == end:
            implied = candidate
        return Counterfeit(
            replace(fact, value=candidate, sentence=_rewrite(fact, candidate)), implied
        )
    raise ValueError(f"no counterfeit value for fact {fact.id}")


def assign_facts(
    universe: Universe,
    question: Question,
    *,
    population: int,
    per_agent: int,
    redundancy: int,
    seed: int,
) -> tuple[tuple[Fact, ...], ...]:
    """Distribute the gold facts and distractors over a population of agents.

    Each gold fact is held by exactly `redundancy` agents and no agent holds two.
    Distractors exclude the gold facts, every fact about the related person and
    every statement of the question's relation for the start person, so no agent
    can answer or shortcut alone. `ceil(free slots / redundancy)` distinct
    distractors are drawn and their copies dealt cyclically, agent after agent,
    so each is held by at most `redundancy` agents and never twice by one agent.

    Args:
        universe: Universe the question was drawn from.
        question: Two-hop question whose gold facts are distributed.
        population: Number of agents.
        per_agent: Facts held by each agent.
        redundancy: Holders of each gold fact.
        seed: Seed of the holder choice, the distractor draw and the shuffles.

    Returns:
        One tuple of `per_agent` distinct facts per agent, in shuffled order.

    Raises:
        ValueError: A size is not positive, `2 * redundancy > population`, or the
            universe has too few eligible distractors.
    """
    if min(population, per_agent, redundancy) < 1 or 2 * redundancy > population:
        raise ValueError("need positive sizes and 2 * redundancy <= population")
    link, end = question.hops
    rng = random.Random(seed)
    holders = rng.sample(range(population), 2 * redundancy)
    agents: list[list[Fact]] = [[] for _ in range(population)]
    for rank, agent in enumerate(holders):
        agents[agent].append(question.hops[rank // redundancy])
    pool = [
        f
        for f in universe.facts
        if f.subject != end.subject
        and not (f.subject == link.subject and f.relation == link.relation)
        and f not in question.hops
    ]
    slots = population * per_agent - 2 * redundancy
    needed = math.ceil(slots / redundancy)
    if needed > len(pool):
        raise ValueError(f"need {needed} distractors, universe offers {len(pool)}")
    distractors = rng.sample(pool, needed)
    dealt = 0
    for held in agents:
        free = per_agent - len(held)
        held.extend(distractors[(dealt + k) % needed] for k in range(free))
        dealt += free
    for held in agents:
        rng.shuffle(held)
    return tuple(tuple(held) for held in agents)
