"""`BasicSearch`: the query it builds and how it uses the pool. Searching itself is covered in
``test_search_runner.py``."""

from datetime import date

import pytest

from litsynth.agents.base import AgentDeps
from litsynth.agents.basic_search import BasicSearch, build_query
from litsynth.agents.stages import SearchInput
from litsynth.core.errors import AgentDependencyError, SearchError, SourceError
from litsynth.core.models import Paper, PaperIds, ResearchBrief
from litsynth.core.settings import Settings
from litsynth.sources.base import SEARCH, SourceQuery
from litsynth.testing.sources import FakeSourcePool, raising, returning

BRIEF = ResearchBrief(
    question="How is RAG used in maintenance?", subject="RAG", since=date(2023, 1, 1)
)


def agent_for(pool: FakeSourcePool) -> BasicSearch:
    return BasicSearch(AgentDeps(settings=Settings(_env_file=None), sources=pool.factory()))


@pytest.mark.parametrize(
    ("subject", "domain", "expected"),
    [
        ("RAG", None, "RAG"),
        (None, None, "How is RAG used?"),
        ("RAG", "industrial  maintenance", "RAG industrial maintenance"),
        (
            "RAG for industrial maintenance",
            "Industrial Maintenance",
            "RAG for industrial maintenance",
        ),
    ],
)
def test_build_query(subject: str | None, domain: str | None, expected: str) -> None:
    brief = ResearchBrief(question="How is RAG used?", subject=subject, domain=domain)
    assert build_query(brief) == expected


async def test_one_query_on_every_source() -> None:
    found = Paper(ids=PaperIds(doi="10.5555/a.1"), title="A paper", sources=("a",))
    pool = FakeSourcePool({"a": returning(found), "b": raising(SourceError("b", "down"))})
    output = await agent_for(pool)(SearchInput(brief=BRIEF, max_results=500))
    assert output.papers == (found,)
    assert output.notes == ("b: down",)
    assert output.queries == ("RAG",)
    expected = [SourceQuery(text="RAG", since=date(2023, 1, 1), limit=200)]
    assert all(source.queries == expected for source in pool.sources.values())
    assert pool.kinds == [SEARCH]
    assert pool.closed


async def test_search_error_closes_the_pool() -> None:
    pool = FakeSourcePool({"a": raising(SourceError("a", "down"))})
    with pytest.raises(SearchError, match="a: down"):
        await agent_for(pool)(SearchInput(brief=BRIEF))
    assert pool.closed


async def test_needs_injected_sources() -> None:
    agent = BasicSearch(AgentDeps(settings=Settings(_env_file=None)))
    with pytest.raises(AgentDependencyError, match="needs sources"):
        await agent(SearchInput(brief=BRIEF))
