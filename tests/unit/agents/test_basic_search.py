"""`BasicSearch` with fake sources: query building, concurrency and graceful degradation."""

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import date

import pytest

from litsynth.agents.base import AgentDeps
from litsynth.agents.basic_search import BasicSearch, build_query
from litsynth.agents.stages import SearchInput, SearchOutput
from litsynth.core.errors import AgentDependencyError, SearchError, SourceError
from litsynth.core.models import Paper, PaperIds, ResearchBrief
from litsynth.core.settings import Settings
from litsynth.sources.base import SEARCH, PoolKind, SourcePool, SourceQuery

BRIEF = ResearchBrief(
    question="How is RAG used in maintenance?", subject="RAG", since=date(2023, 1, 1)
)
Behaviour = Callable[[SourceQuery], Awaitable[list[Paper]]]


def paper(source: str, n: int = 0) -> Paper:
    return Paper(
        ids=PaperIds(doi=f"10.5555/{source}.{n}"), title=f"{source} paper {n}", sources=(source,)
    )


def returning(*papers: Paper, delay: float = 0.0) -> Behaviour:
    async def search(query: SourceQuery) -> list[Paper]:
        await asyncio.sleep(delay)
        return list(papers)

    return search


def raising(error: BaseException) -> Behaviour:
    async def search(query: SourceQuery) -> list[Paper]:
        raise error

    return search


class FakeSource:
    def __init__(self, name: str, behaviour: Behaviour) -> None:
        self.name = name
        self.behaviour = behaviour
        self.queries: list[SourceQuery] = []

    async def search(self, query: SourceQuery) -> list[Paper]:
        self.queries.append(query)
        return await self.behaviour(query)


class FakePool:
    def __init__(
        self, sources: Mapping[str, Behaviour], skipped: Mapping[str, str], timeout: float
    ) -> None:
        self.sources = {name: FakeSource(name, b) for name, b in sources.items()}
        self.skipped = dict(skipped)
        self.timeout = timeout
        self.closed = False
        self.kinds: list[Collection[PoolKind]] = []

    def total_timeout(self, name: str) -> float:
        return self.timeout


def agent_for(
    sources: Mapping[str, Behaviour],
    skipped: Mapping[str, str] | None = None,
    timeout: float = 5.0,
) -> tuple[BasicSearch, FakePool]:
    pool = FakePool(sources, skipped or {}, timeout)

    @asynccontextmanager
    async def open_pool() -> AsyncIterator[SourcePool]:
        try:
            yield pool
        finally:
            pool.closed = True

    def factory(kinds: Collection[PoolKind]) -> AbstractAsyncContextManager[SourcePool]:
        pool.kinds.append(kinds)
        return open_pool()

    return BasicSearch(AgentDeps(settings=Settings(_env_file=None), sources=factory)), pool


async def search(
    agent: BasicSearch, max_results: int = 10, brief: ResearchBrief = BRIEF
) -> SearchOutput:
    return await agent(SearchInput(brief=brief, max_results=max_results))


# --- the query -------------------------------------------------------------------------------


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


async def test_query_since_and_limit_reach_every_source() -> None:
    agent, pool = agent_for({"a": returning(), "b": returning()})
    await search(agent, max_results=500)
    for source in pool.sources.values():
        assert source.queries == [SourceQuery(text="RAG", since=date(2023, 1, 1), limit=200)]
    assert pool.closed
    assert pool.kinds == [SEARCH]


# --- results and notes -----------------------------------------------------------------------


async def test_papers_in_source_order_with_notes() -> None:
    agent, _ = agent_for(
        {
            "a": returning(paper("a", 1), paper("a", 2), delay=0.02),
            "b": returning(paper("b")),
            "c": returning(),
        },
        skipped={"scholar": "needs SERPAPI_API_KEY in .env"},
    )
    output = await search(agent)
    assert [p.title for p in output.papers] == ["a paper 1", "a paper 2", "b paper 0"]
    assert output.notes == ("scholar: skipped, needs SERPAPI_API_KEY in .env", "c: no results")


async def test_sources_run_concurrently() -> None:
    agent, _ = agent_for({name: returning(paper(name), delay=0.2) for name in "abcd"})
    start = time.perf_counter()
    output = await search(agent)
    assert len(output.papers) == 4
    assert time.perf_counter() - start < 0.6


@pytest.mark.parametrize(
    ("behaviour", "note"),
    [
        (raising(SourceError("b", "HTTP 400: bad query")), "b: HTTP 400: bad query"),
        (
            raising(RuntimeError("connection closed")),
            "b: unexpected error (RuntimeError: connection closed)",
        ),
        (returning(paper("b"), delay=1.0), "b: timed out after 0.1 s"),
    ],
    ids=["source-error", "crashed-server", "total-timeout"],
)
async def test_one_failing_source_only_drops_itself(behaviour: Behaviour, note: str) -> None:
    agent, _ = agent_for({"a": returning(paper("a")), "b": behaviour}, timeout=0.1)
    output = await search(agent)
    assert [p.title for p in output.papers] == ["a paper 0"]
    assert output.notes == (note,)


async def test_a_source_with_no_results_still_counts_as_searched() -> None:
    agent, _ = agent_for({"a": returning(), "b": raising(SourceError("b", "down"))})
    output = await search(agent)
    assert output.papers == ()
    assert output.notes == ("b: down", "a: no results")


# --- when nothing can be searched ------------------------------------------------------------


async def test_every_source_failing_stops_the_search() -> None:
    agent, pool = agent_for(
        {"a": raising(SourceError("a", "down")), "b": raising(RuntimeError("boom"))},
        skipped={"scholar": "needs SERPAPI_API_KEY in .env"},
    )
    with pytest.raises(SearchError, match=r"a: down; b: unexpected error .*; scholar: skipped"):
        await search(agent)
    assert pool.closed


async def test_no_enabled_source_stops_the_search() -> None:
    agent, _ = agent_for({})
    with pytest.raises(SearchError, match="no source is enabled"):
        await search(agent)


async def test_cancellation_is_not_swallowed() -> None:
    agent, _ = agent_for({"a": raising(asyncio.CancelledError())})
    with pytest.raises(asyncio.CancelledError):
        await search(agent)


async def test_needs_injected_sources() -> None:
    agent = BasicSearch(AgentDeps(settings=Settings(_env_file=None)))
    with pytest.raises(AgentDependencyError, match="needs sources"):
        await search(agent)
