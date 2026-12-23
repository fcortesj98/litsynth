"""Query planning: the prompt's user part, reading the model's JSON, and the checked query list."""

from datetime import date

import pytest

from litsynth.agents.query_plan import (
    MAX_EARLIER,
    MAX_GENERATED,
    brief_text,
    checked_queries,
    earlier_text,
    parse_query_plan,
    plan_queries,
)
from litsynth.core.models import ResearchBrief
from litsynth.testing.fakes import fake_chat_model

BRIEF = ResearchBrief(
    question="How is RAG used in maintenance?", subject="RAG", domain="maintenance"
)


def test_brief_text_has_only_the_fields_set() -> None:
    full = ResearchBrief(
        question="Q?",
        subject="RAG",
        domain="maintenance",
        inclusion=("industrial case", "evaluation"),
        exclusion=("medical",),
        since=date(2023, 1, 1),
    )
    assert brief_text(full) == (
        "Research question: Q?\nSubject: RAG\nDomain: maintenance\n"
        "Include: industrial case; evaluation\nExclude: medical\nPublished since: 2023-01-01"
    )
    assert brief_text(ResearchBrief(question="Q?")) == "Research question: Q?"


@pytest.mark.parametrize(
    "content",
    [
        '{"queries": ["a b", "c d"]}',
        '```json\n{"queries": ["a b", "c d"]}\n```',
        'Here you go:\n{"queries": ["a b", "c d"]}\nGood luck.',
    ],
    ids=["plain", "fenced", "surrounded"],
)
def test_parse_query_plan(content: str) -> None:
    assert parse_query_plan(content).queries == ["a b", "c d"]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("no json here", "no JSON object"),
        ('{"queries": [', "no JSON object"),
        ('{"queries": "a b"}', "invalid query list"),
        ("{not json}", "invalid JSON"),
    ],
)
def test_parse_query_plan_failures(content: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_query_plan(content)


def test_checked_queries_put_the_base_first_and_clean_up() -> None:
    generated = [
        "rag MAINTENANCE",  # same as the base query
        "  retrieval-augmented   generation maintenance ",
        "",
        "x" * 151,
        "llm fault diagnosis",
        "Retrieval-augmented generation maintenance",
        "knowledge graph maintenance",
        "condition monitoring llm",
        "one too many",
    ]
    assert checked_queries(BRIEF, generated) == (
        "RAG maintenance",
        "retrieval-augmented generation maintenance",
        "llm fault diagnosis",
        "knowledge graph maintenance",
        "condition monitoring llm",
    )
    assert len(checked_queries(BRIEF, generated)) == 1 + MAX_GENERATED


def test_built_in_queries_follow_the_base_and_do_not_use_up_generated_ones() -> None:
    generated = ["RAG  Review", "g1", "g2", "g3", "g4", "g5"]
    expected = ("RAG maintenance", "RAG review", "g1", "g2", "g3", "g4")
    assert checked_queries(BRIEF, generated, built_in=["RAG review"]) == expected
    # A built-in query equal to the base one doesn't make room for a fifth generated query.
    assert len(checked_queries(BRIEF, generated[1:], built_in=["rag maintenance"])) == 5


async def test_plan_queries_uses_the_model_answer() -> None:
    llm = fake_chat_model(['{"queries": ["llm fault diagnosis"]}'])
    assert await plan_queries(llm, "system", BRIEF, agent="llm_search") == (
        ("RAG maintenance", "llm fault diagnosis"),
        (),
    )


async def test_unreadable_answer_falls_back_to_the_base_query() -> None:
    llm = fake_chat_model(["Sorry, I cannot help with that."])
    queries, notes = await plan_queries(llm, "system", BRIEF, agent="llm_search")
    assert queries == ("RAG maintenance",)
    assert notes == (
        "llm_search: the model's queries could not be read, so only the built-in ones were used",
    )


# --- later runs -----------------------------------------------------------------------------

EARLIER = ("RAG maintenance", "RAG review", "llm fault diagnosis")


def test_new_queries_come_first_on_later_runs() -> None:
    generated = ["LLM  fault diagnosis", "rag review", "g1", "G1", "g2", "g3", "g4", "g5"]
    expected = ("g1", "g2", "g3", "g4", "RAG maintenance", "RAG review")
    assert checked_queries(BRIEF, generated, built_in=["RAG review"], earlier=EARLIER) == expected


def test_only_the_latest_queries_are_shown() -> None:
    assert earlier_text(()) == ""
    assert earlier_text(("a", "b")) == "\n\nQueries already run:\n- a\n- b"
    shown = earlier_text([f"q{i}" for i in range(MAX_EARLIER + 5)])
    assert "- q4\n" not in shown
    assert shown.count("- q") == MAX_EARLIER


async def test_nothing_new_from_the_model_is_noted() -> None:
    llm = fake_chat_model(['{"queries": ["LLM fault diagnosis"]}'])
    queries, notes = await plan_queries(llm, "system", BRIEF, agent="llm_search", earlier=EARLIER)
    assert queries == ("RAG maintenance",)
    assert notes == ("llm_search: the model had no new query, so only the built-in ones were used",)
