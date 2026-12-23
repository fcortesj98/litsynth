"""`LlmScreen` with a fake chat model: prompt, labels, parsing, the repair request and failures."""

import json
from datetime import date
from decimal import Decimal
from typing import Any
from uuid import UUID

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from litsynth.agents.base import AgentDeps
from litsynth.agents.llm_screen import SYSTEM_PROMPT, LlmScreen
from litsynth.agents.llm_screen.parse import parse_batch
from litsynth.agents.llm_screen.prompt import (
    MAX_ABSTRACT_CHARS,
    TEXT_HEAD_CHARS,
    document_block,
    excerpt,
    user_message,
)
from litsynth.agents.stages import ScreenInput, ScreenItem
from litsynth.core.errors import BudgetExceededError, ScreeningError
from litsynth.core.models import Author, Paper, PaperIds, ResearchBrief
from litsynth.core.settings import Settings
from litsynth.llm.factory import ModelPricing
from litsynth.llm.usage import UsageTracker
from litsynth.screening.models import MAX_EXCERPT_CHARS
from litsynth.testing.fakes import fake_chat_model, token_usage

BRIEF = ResearchBrief(
    question="How is RAG used in maintenance?",
    subject="RAG",
    domain="industrial maintenance",
    since=date(2023, 1, 1),
)
FIRST = Paper(
    ids=PaperIds(doi="10.5555/a.1"),
    title="A RAG assistant for maintenance",
    year=2024,
    venue="Journal of Examples",
    publication_type="journal-article",
    is_peer_reviewed=True,
    authors=tuple(Author(name=n) for n in ("A One", "B Two", "C Three", "D Four")),
    abstract="We build a retrieval-augmented assistant for technicians.",
)
SECOND = Paper(title="A web page", url="https://example.org/a", publication_type="web_page")
ALL_YES = {
    "central_subject": "yes",
    "research_document": "yes",
    "verifiable_contribution": "yes",
    "domain_match": "yes",
}


def decision(key: str, relevance: int = 4, **changes: Any) -> dict[str, Any]:
    return {
        "key": key,
        "type": "paper",
        "subjects": ["rag", "maintenance"],
        "relevance": relevance,
        "conditions": ALL_YES,
        "reason": "Builds a RAG assistant for maintenance.",
        **changes,
    }


def answer(*decisions: dict[str, Any]) -> str:
    return json.dumps({"decisions": list(decisions)})


GOOD = answer(decision("D1", 5), decision("D2", 1, type="other"))


class Recorder(BaseCallbackHandler):
    def __init__(self) -> None:
        self.prompts: list[list[BaseMessage]] = []

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        **kw: Any,
    ) -> None:
        self.prompts.extend(messages)


def screen_input(*papers: Paper, stage: Any = "abstract", text: str | None = None) -> ScreenInput:
    items = tuple(ScreenItem(paper=p, text=text) for p in papers)
    return ScreenInput(brief=BRIEF, stage=stage, items=items)


def agent_for(*answers: str, callbacks: tuple[BaseCallbackHandler, ...] = ()) -> LlmScreen:
    deps = AgentDeps(
        settings=Settings(_env_file=None),
        llm=fake_chat_model(list(answers), usage=token_usage(500, 100)),
        callbacks=callbacks,
    )
    return LlmScreen(deps)


# --- prompt ---------------------------------------------------------------------------------


def test_document_block_with_full_metadata_and_text() -> None:
    block = document_block(0, ScreenItem(paper=FIRST, text="Body text."))
    assert block.splitlines() == [
        "[D1]",
        "Title: A RAG assistant for maintenance",
        "Year: 2024 | Venue: Journal of Examples | Type reported by the source: journal_article"
        " | Peer reviewed: yes",
        "Authors: A One, B Two, C Three et al.",
        "Abstract: We build a retrieval-augmented assistant for technicians.",
        "Text excerpt:",
        "Body text.",
    ]


def test_document_block_with_little_metadata() -> None:
    long_abstract = Paper(
        title="Long", abstract="x" * (MAX_ABSTRACT_CHARS + 50), is_peer_reviewed=False
    )
    assert document_block(1, ScreenItem(paper=SECOND)).splitlines() == [
        "[D2]",
        "Title: A web page",
        "Year: unknown | Type reported by the source: web_page",
        "URL: https://example.org/a",
        "Abstract: none",
    ]
    block = document_block(0, ScreenItem(paper=long_abstract))
    assert "Peer reviewed: no" in block
    assert block.endswith("x" * MAX_ABSTRACT_CHARS)


def test_excerpt_keeps_the_beginning_and_the_end() -> None:
    assert excerpt("  short text  ") == "short text"
    text = "h" * TEXT_HEAD_CHARS + "m" * 5_000 + "t" * (MAX_EXCERPT_CHARS - TEXT_HEAD_CHARS)
    cut = excerpt(text)
    head, gap, tail = cut.split("\n")
    assert head == "h" * TEXT_HEAD_CHARS
    assert gap == "[... 5000 characters omitted ...]"
    assert tail == "t" * (MAX_EXCERPT_CHARS - TEXT_HEAD_CHARS)


def test_user_message_has_the_brief_the_pass_and_the_labels() -> None:
    message = user_message(BRIEF, "full", [ScreenItem(paper=FIRST), ScreenItem(paper=SECOND)])
    assert message.startswith("Research question: How is RAG used in maintenance?")
    assert "Pass: full text." in message
    assert "Documents (2: D1, D2):" in message
    assert "Pass: abstracts." in user_message(BRIEF, "abstract", [ScreenItem(paper=FIRST)])


def test_system_prompt_follows_the_method() -> None:
    for words in ("0 to 5", "central_subject", "domain_match", '"decisions"', "Do not judge the"):
        assert words in SYSTEM_PROMPT
    assert '"status"' not in SYSTEM_PROMPT


# --- parsing --------------------------------------------------------------------------------


def test_parse_batch_tolerates_fences_and_label_case() -> None:
    content = "Here you go:\n```json\n" + answer(decision(" d2 "), decision("D1")) + "\n```"
    judgements = parse_batch(content, ["D1", "D2"])
    assert [j.key for j in judgements] == ["D2", "D1"]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("no json", "no JSON object"),
        (json.dumps({"decisions": "D1"}), "decisions"),
        (json.dumps({"decisions": ["D1", decision("D2")]}), r"decisions\.0"),
        (answer(decision("D1", 9), decision("D2")), r"decisions\.0\.relevance"),
        (answer(decision("D1", status="accepted"), decision("D2")), "status"),
        (answer(decision("D1")), "missing: D2"),
        (answer(decision("D1"), decision("D2"), decision("D3")), "unexpected: D3"),
        (answer(decision("D1"), decision("D1"), decision("D2")), "duplicated: D1"),
    ],
)
def test_parse_batch_failures(content: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_batch(content, ["D1", "D2"])


def test_parse_batch_summarizes_many_errors() -> None:
    bad = {"key": "D1"}
    with pytest.raises(ValueError, match=r"and \d+ more"):
        parse_batch(answer(bad, bad, bad), ["D1"])


# --- the agent ------------------------------------------------------------------------------


async def test_judgements_carry_the_paper_keys() -> None:
    recorder = Recorder()
    cleaned = answer(decision("D1", 5, subjects="RAG, Study, maintenance"), decision("D2", 1))
    output = await agent_for(cleaned, callbacks=(recorder,))(screen_input(FIRST, SECOND))

    first, second = output.judgements
    assert (first.key, first.relevance) == (FIRST.key, 5)
    assert first.subjects == ("rag", "maintenance")
    assert first.cleanup  # the cleanup notes survive the key change
    assert second.key == SECOND.key
    (prompt,) = recorder.prompts
    assert isinstance(prompt[0], SystemMessage)
    assert prompt[0].content == SYSTEM_PROMPT
    assert "[D2]" in str(prompt[1].content)


async def test_the_system_prompt_is_the_same_for_both_passes() -> None:
    recorder = Recorder()
    one = answer(decision("D1"))
    agent = agent_for(one, one, callbacks=(recorder,))
    await agent(screen_input(FIRST))
    await agent(screen_input(FIRST, stage="full", text="Body."))
    assert recorder.prompts[0][0] == recorder.prompts[1][0]
    assert recorder.prompts[0][1] != recorder.prompts[1][1]


async def test_an_unusable_answer_gets_one_repair_request() -> None:
    recorder = Recorder()
    agent = agent_for(answer(decision("D1")), GOOD, callbacks=(recorder,))
    output = await agent(screen_input(FIRST, SECOND))

    assert [j.key for j in output.judgements] == [FIRST.key, SECOND.key]
    first, retry = recorder.prompts
    assert retry[: len(first)] == first
    assert isinstance(retry[-2], AIMessage)
    assert isinstance(retry[-1], HumanMessage)
    assert "missing: D2" in str(retry[-1].content)
    assert "each of D1, D2" in str(retry[-1].content)


async def test_two_unusable_answers_fail_the_batch() -> None:
    papers = [Paper(ids=PaperIds(doi=f"10.5555/x.{i}"), title=f"P{i}") for i in range(5)]
    with pytest.raises(ScreeningError, match="even after asking again") as caught:
        await agent_for("nothing", "still nothing")(screen_input(*papers))
    message = str(caught.value)
    assert "batch of 5 documents (abstract pass)" in message
    assert "doi:10.5555/x.0, doi:10.5555/x.1, doi:10.5555/x.2 and 2 more" in message
    assert "config/models.yaml" in message


async def test_budget_errors_are_not_retried() -> None:
    tracker = UsageTracker(cap_usd=Decimal("0.01"))
    pricing = ModelPricing(input_per_mtok=Decimal(1), output_per_mtok=Decimal(1))
    tracker.record(
        "llm_screen", tracker.summary().total.model_copy(update={"cost_usd": Decimal(1)})
    )
    agent = agent_for(GOOD, callbacks=(tracker.handler("llm_screen", pricing),))
    with pytest.raises(BudgetExceededError):
        await agent(screen_input(FIRST, SECOND))
