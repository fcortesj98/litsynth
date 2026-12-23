"""`McpRetrieve` with fake routes: route order, skipping, failures, time limits, concurrency."""

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager

import pytest

import litsynth.agents.mcp_retrieve.agent as retrieve_module
from litsynth.agents.base import AgentDeps
from litsynth.agents.mcp_retrieve import McpRetrieve
from litsynth.agents.stages import RetrieveInput, RetrieveOutput
from litsynth.core.errors import AgentDependencyError, SourceError
from litsynth.core.models import Paper, PaperIds, ParsedText, Section
from litsynth.core.settings import Settings
from litsynth.sources.base import FULLTEXT, PoolKind, SourcePool

Fetch = Callable[[PaperIds], Awaitable[ParsedText]]


def paper(n: int, **ids: str) -> Paper:
    return Paper(ids=PaperIds(doi=f"10.5555/p.{n}", **ids), title=f"Paper {n}")


def text(value: str, delay: float = 0.0) -> Fetch:
    async def fetch(ids: PaperIds) -> ParsedText:
        await asyncio.sleep(delay)
        return ParsedText(text=value)

    return fetch


def failing(error: BaseException) -> Fetch:
    async def fetch(ids: PaperIds) -> ParsedText:
        raise error

    return fetch


class FakeRoute:
    def __init__(self, name: str, fetch: Fetch, needs: str = "doi") -> None:
        self.name = name
        self.needs = needs
        self._fetch = fetch
        self.calls: list[PaperIds] = []

    def accepts(self, ids: PaperIds) -> bool:
        return getattr(ids, self.needs) is not None

    async def fetch(self, ids: PaperIds) -> ParsedText:
        self.calls.append(ids)
        return await self._fetch(ids)


class FakePool:
    def __init__(self, routes: list[FakeRoute], skipped: Mapping[str, str], timeout: float) -> None:
        self.sources: dict[str, object] = {}
        self.skipped: dict[str, str] = {}
        self.routes = {route.name: route for route in routes}
        self.skipped_routes = dict(skipped)
        self.timeout = timeout
        self.kinds: list[Collection[PoolKind]] = []
        self.closed = False

    def total_timeout(self, name: str) -> float:  # pragma: no cover - search only
        return self.timeout

    def route_timeout(self, name: str) -> float:
        return self.timeout


def agent_for(
    routes: list[FakeRoute], skipped: Mapping[str, str] | None = None, timeout: float = 5.0
) -> tuple[McpRetrieve, FakePool]:
    pool = FakePool(routes, skipped or {}, timeout)

    @asynccontextmanager
    async def open_pool() -> AsyncIterator[SourcePool]:
        try:
            yield pool  # type: ignore[misc]
        finally:
            pool.closed = True

    def factory(kinds: Collection[PoolKind]) -> AbstractAsyncContextManager[SourcePool]:
        pool.kinds.append(kinds)
        return open_pool()

    deps = AgentDeps(settings=Settings(_env_file=None), sources=factory)
    return McpRetrieve(deps), pool


async def retrieve(agent: McpRetrieve, *papers: Paper) -> RetrieveOutput:
    return await agent(RetrieveInput(papers=papers))


async def test_first_route_with_text_wins_in_order() -> None:
    pmc = FakeRoute("pmc", text("from pmc"), needs="pmid")
    oa = FakeRoute("oa", text("from oa"))
    late = FakeRoute("late", text("never used"))
    agent, pool = agent_for([pmc, oa, late])
    output = await retrieve(agent, paper(1, pmid="111"), paper(2))
    assert [(d.paper_key, d.status, d.text, d.route) for d in output.documents] == [
        ("doi:10.5555/p.1", "full_text", "from pmc", "pmc"),
        ("doi:10.5555/p.2", "full_text", "from oa", "oa"),
    ]
    assert len(pmc.calls) == 1  # paper 2 has no PMID, so pmc was skipped for it
    assert late.calls == []
    assert output.notes == ()
    assert pool.kinds == [FULLTEXT]
    assert pool.closed


async def test_failing_routes_fall_through_to_the_next() -> None:
    routes = [
        FakeRoute("a", failing(SourceError("a", "no full text (72 characters): Error: no PDF"))),
        FakeRoute("b", failing(RuntimeError("server died"))),
        FakeRoute("c", text("slow", delay=1.0)),
        FakeRoute("d", text("from d")),
    ]
    agent, _ = agent_for(routes, timeout=0.1)
    output = await retrieve(agent, paper(1))
    assert output.documents[0].route == "d"
    assert output.notes == ()


async def test_paper_without_text_is_unavailable_with_reasons() -> None:
    routes = [
        FakeRoute("pmc", text("unused"), needs="pmid"),
        FakeRoute("oa", failing(SourceError("oa", "no full text (0 characters): " + "x" * 300))),
        FakeRoute("s2", text("slow", delay=1.0)),
    ]
    agent, _ = agent_for(
        routes, skipped={"publisher": "needs WILEY_TDM_TOKEN in .env"}, timeout=0.1
    )
    output = await retrieve(agent, paper(1))
    assert output.documents[0].status == "unavailable"
    assert output.documents[0].text is None
    skipped, reasons = output.notes
    assert skipped == "publisher: skipped, needs WILEY_TDM_TOKEN in .env"
    assert reasons.startswith("doi:10.5555/p.1: oa: no full text (0 characters): xxx")
    assert reasons.endswith("; s2: timed out after 0.1 s")
    assert len(reasons) < 200


async def test_paper_with_no_matching_route() -> None:
    agent, _ = agent_for([FakeRoute("arxiv", text("unused"), needs="arxiv")])
    output = await retrieve(agent, paper(1))
    assert output.notes == ("doi:10.5555/p.1: no route for its identifiers",)


async def test_sections_and_pages_are_kept() -> None:
    sections = (Section(title="Methods", kind="methods", start=0, end=14),)
    parsed = ParsedText(text="Methods\n\nWords", sections=sections, page_starts=(0,))

    async def fetch(ids: PaperIds) -> ParsedText:
        return parsed

    agent, _ = agent_for([FakeRoute("a", fetch)])
    [document] = (await retrieve(agent, paper(1))).documents
    assert document.parsed == parsed


async def test_total_time_per_paper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retrieve_module, "PAPER_TIMEOUT_SECONDS", 0.15)
    routes = [FakeRoute(name, text("slow", delay=1.0)) for name in "abc"]
    agent, _ = agent_for(routes, timeout=0.1)
    output = await retrieve(agent, paper(1))
    assert output.notes == ("doi:10.5555/p.1: a: timed out after 0.1 s; stopped after 0.15 s",)


async def test_papers_run_concurrently_up_to_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retrieve_module, "MAX_CONCURRENT_PAPERS", 2)
    active = peak = 0

    async def fetch(ids: PaperIds) -> ParsedText:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.1)
        active -= 1
        return ParsedText(text="text")

    agent, _ = agent_for([FakeRoute("a", fetch)])
    start = time.perf_counter()
    output = await retrieve(agent, *(paper(n) for n in range(4)))
    assert len(output.documents) == 4
    assert peak == 2
    assert time.perf_counter() - start < 0.35


async def test_no_papers_opens_nothing() -> None:
    agent, pool = agent_for([FakeRoute("a", text("unused"))])
    assert await retrieve(agent) == RetrieveOutput()
    assert pool.kinds == []


async def test_cancellation_is_not_swallowed() -> None:
    agent, _ = agent_for([FakeRoute("a", failing(asyncio.CancelledError()))])
    with pytest.raises(asyncio.CancelledError):
        await retrieve(agent, paper(1))


async def test_needs_injected_sources() -> None:
    agent = McpRetrieve(AgentDeps(settings=Settings(_env_file=None)))
    with pytest.raises(AgentDependencyError, match="needs sources"):
        await retrieve(agent, paper(1))
