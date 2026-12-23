"""`LlmSearch` with a fake chat model and fake sources: prompt, queries, searching and failures."""

from datetime import date
from decimal import Decimal
from typing import Any
from uuid import UUID

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from litsynth.agents.base import AgentDeps
from litsynth.agents.llm_search import SYSTEM_PROMPT, LlmSearch
from litsynth.agents.llm_search.agent import review_query
from litsynth.agents.stages import SearchInput
from litsynth.core.errors import AgentDependencyError, BudgetExceededError, SourceError
from litsynth.core.models import Paper, PaperIds, ResearchBrief
from litsynth.core.settings import Settings
from litsynth.llm.factory import ModelPricing
from litsynth.llm.usage import UsageTracker
from litsynth.sources.base import SEARCH
from litsynth.testing.fakes import fake_chat_model, token_usage
from litsynth.testing.sources import FakeSourcePool, raising, returning

BRIEF = ResearchBrief(
    question="How is RAG used in maintenance?",
    subject="RAG",
    domain="maintenance",
    since=date(2023, 1, 1),
)
ANSWER = '{"queries": ["retrieval-augmented generation maintenance", "llm fault diagnosis"]}'
FOUND = Paper(ids=PaperIds(doi="10.5555/a.1"), title="A paper", sources=("a",))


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


def agent_for(
    pool: FakeSourcePool, answer: str = ANSWER, *callbacks: BaseCallbackHandler
) -> LlmSearch:
    deps = AgentDeps(
        settings=Settings(_env_file=None),
        llm=fake_chat_model([answer], usage=token_usage(300, 40)),
        callbacks=callbacks,
        sources=pool.factory(),
    )
    return LlmSearch(deps)


async def test_generated_queries_run_on_every_source() -> None:
    pool = FakeSourcePool(
        {"a": returning(FOUND), "scholar": returning()}, max_queries={"scholar": 1}
    )
    recorder = Recorder()
    output = await agent_for(pool, ANSWER, recorder)(SearchInput(brief=BRIEF, max_results=40))

    assert output.queries == (
        "RAG maintenance",
        "RAG review",
        "retrieval-augmented generation maintenance",
        "llm fault diagnosis",
    )
    assert [q.text for q in pool.sources["a"].queries] == list(output.queries)
    assert {(q.since, q.limit) for q in pool.sources["a"].queries} == {(date(2023, 1, 1), 10)}
    assert [q.text for q in pool.sources["scholar"].queries] == ["RAG maintenance"]
    assert output.papers == (FOUND,) * 4
    assert output.notes == ("scholar: no results",)
    assert pool.kinds == [SEARCH]
    assert pool.closed

    (prompt,) = recorder.prompts
    assert isinstance(prompt[0], SystemMessage)
    assert prompt[0].content == SYSTEM_PROMPT
    assert isinstance(prompt[1], HumanMessage)
    assert "Research question: How is RAG used in maintenance?" in str(prompt[1].content)


async def test_unreadable_answer_still_searches_the_built_in_queries() -> None:
    pool = FakeSourcePool({"a": returning(FOUND), "b": raising(SourceError("b", "down"))})
    output = await agent_for(pool, "I would search for RAG.")(SearchInput(brief=BRIEF))
    assert output.queries == ("RAG maintenance", "RAG review")
    assert output.notes == (
        "llm_search: the model's queries could not be read, so only the built-in ones were used",
        "b: all 2 queries failed (down)",
    )


@pytest.mark.parametrize(
    ("subject", "expected"),
    [
        ("RAG", "RAG review"),
        (None, "How is RAG used in maintenance review"),
        ("Systematic Review automation", "Systematic Review automation"),
    ],
)
def test_review_query(subject: str | None, expected: str) -> None:
    assert review_query(BRIEF.model_copy(update={"subject": subject})) == expected


async def test_model_usage_is_tracked_and_the_budget_enforced() -> None:
    tracker = UsageTracker(cap_usd=Decimal("0.000001"))
    pricing = ModelPricing(input_per_mtok=Decimal(1), output_per_mtok=Decimal(1))
    tracker.record(
        "llm_search", tracker.summary().total.model_copy(update={"cost_usd": Decimal(1)})
    )
    pool = FakeSourcePool({"a": returning(FOUND)})
    agent = agent_for(pool, ANSWER, tracker.handler("llm_search", pricing))
    with pytest.raises(BudgetExceededError):
        await agent(SearchInput(brief=BRIEF))
    assert pool.kinds == []  # no source is opened when the model call is refused


async def test_needs_injected_sources() -> None:
    agent = LlmSearch(AgentDeps(settings=Settings(_env_file=None), llm=fake_chat_model([ANSWER])))
    with pytest.raises(AgentDependencyError, match="needs sources"):
        await agent(SearchInput(brief=BRIEF))


async def test_a_later_run_uses_new_queries_on_limited_sources() -> None:
    pool = FakeSourcePool({"a": returning(), "scholar": returning()}, max_queries={"scholar": 1})
    recorder = Recorder()
    earlier = {"llm_search": ("RAG maintenance", "RAG review"), "web_research": ("a web query",)}
    output = await agent_for(pool, ANSWER, recorder)(
        SearchInput(brief=BRIEF, earlier_queries=earlier)
    )
    assert output.queries == (
        "retrieval-augmented generation maintenance",
        "llm fault diagnosis",
        "RAG maintenance",
        "RAG review",
    )
    assert [q.text for q in pool.sources["scholar"].queries] == [output.queries[0]]
    system, user = recorder.prompts[0]
    assert system.content == SYSTEM_PROMPT  # still the same for every run, so it can be cached
    assert str(user.content).endswith("Queries already run:\n- RAG maintenance\n- RAG review")
