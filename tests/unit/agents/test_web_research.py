"""`WebResearch` with a fake chat model and fake web sources."""

from datetime import date

import pytest

from litsynth.agents.base import AgentDeps
from litsynth.agents.stages import SearchInput
from litsynth.agents.web_research import SYSTEM_PROMPT, WebResearch
from litsynth.core.errors import AgentDependencyError
from litsynth.core.models import Paper, PaperIds, ResearchBrief
from litsynth.core.settings import Settings
from litsynth.sources.base import WEB
from litsynth.testing.fakes import fake_chat_model, token_usage
from litsynth.testing.sources import FakeSourcePool, returning

BRIEF = ResearchBrief(
    question="How is RAG used in maintenance?",
    subject="RAG",
    domain="maintenance",
    since=date(2023, 1, 1),
)
ANSWER = '{"queries": ["rag maintenance technical report", "llm maintenance case study"]}'
PAGE = Paper(title="A white paper | ResearchGate", url="https://example.org/a", sources=("tavily",))
TYPED = Paper(
    ids=PaperIds(doi="10.5555/b.1"), title="A report", publication_type="report", sources=("t",)
)
SHADOW = Paper(title="A copy", url="https://sci-hub.se/10.5555/b.1", sources=("tavily",))


def agent_for(pool: FakeSourcePool, answer: str = ANSWER) -> WebResearch:
    deps = AgentDeps(
        settings=Settings(_env_file=None),
        llm=fake_chat_model([answer], usage=token_usage(300, 40)),
        sources=pool.factory(),
    )
    return WebResearch(deps)


async def test_web_queries_on_web_sources() -> None:
    pool = FakeSourcePool(
        {"tavily": returning(PAGE, TYPED, SHADOW), "google_web": returning()},
        max_queries={"google_web": 1},
    )
    output = await agent_for(pool)(SearchInput(brief=BRIEF, max_results=30))

    assert output.queries == (
        "RAG maintenance",
        "rag maintenance technical report",
        "llm maintenance case study",
    )
    assert [q.text for q in pool.sources["google_web"].queries] == ["RAG maintenance"]
    assert pool.kinds == [WEB]
    assert pool.closed
    assert {(p.title, p.publication_type) for p in output.papers} == {
        ("A white paper", "web_page"),  # without the site name
        ("A report", "report"),
    }
    assert all(not (p.url or "").startswith("https://sci-hub") for p in output.papers)
    assert output.notes == (
        "tavily: 3 results from blocked sites dropped",
        "google_web: no results",
    )


async def test_an_invalid_answer_falls_back_to_the_base_query() -> None:
    pool = FakeSourcePool({"tavily": returning(PAGE)})
    output = await agent_for(pool, "no json here")(SearchInput(brief=BRIEF))
    assert output.queries == ("RAG maintenance",)
    assert output.notes[0].startswith("web_research:")


def test_prompt_is_about_grey_literature() -> None:
    assert "grey literature" in SYSTEM_PROMPT
    assert '{"queries"' in SYSTEM_PROMPT


async def test_needs_sources() -> None:
    deps = AgentDeps(settings=Settings(_env_file=None), llm=fake_chat_model([ANSWER]))
    with pytest.raises(AgentDependencyError, match="needs sources"):
        await WebResearch(deps)(SearchInput(brief=BRIEF))


async def test_a_later_run_starts_with_new_queries() -> None:
    pool = FakeSourcePool({"google_web": returning(PAGE)}, max_queries={"google_web": 1})
    earlier = {"web_research": ("RAG maintenance", "rag maintenance technical report")}
    output = await agent_for(pool)(SearchInput(brief=BRIEF, earlier_queries=earlier))
    assert output.queries == ("llm maintenance case study",)
