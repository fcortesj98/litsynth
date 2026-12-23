"""`AbstractLookup` with fake lookups: batches, order, failures and time limits."""

import asyncio
from collections.abc import AsyncIterator, Collection, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager

import pytest

from litsynth.agents.abstract_lookup import AbstractLookup
from litsynth.agents.base import AgentDeps
from litsynth.agents.stages import EnrichInput, EnrichOutput
from litsynth.core.errors import AgentDependencyError, SourceError
from litsynth.core.models import Paper, PaperIds
from litsynth.core.settings import Settings
from litsynth.sources.base import ABSTRACTS, PoolKind, SourcePool

SETTINGS = Settings(_env_file=None)
PAPERS = tuple(Paper(ids=PaperIds(doi=f"10.5555/p.{n}"), title=f"Paper {n}") for n in range(5))


class FakeLookup:
    """Knows some DOIs; fails with ``error`` from call number ``fail_at`` on."""

    def __init__(
        self,
        name: str,
        known: Mapping[int, str],
        *,
        fail_at: int | None = None,
        error: Exception | None = None,
        delay: float = 0.0,
    ) -> None:
        self.name = name
        self.batch_size = 2
        self.known = {f"10.5555/p.{n}": text for n, text in known.items()}
        self.fail_at = fail_at
        self.error = error or SourceError(name, "HTTP 429, after 4 attempt(s)")
        self.delay = delay
        self.calls: list[list[str]] = []

    async def find(self, dois: Sequence[str]) -> dict[str, str]:
        self.calls.append([doi.removeprefix("10.5555/p.") for doi in dois])
        await asyncio.sleep(self.delay)
        if self.fail_at is not None and len(self.calls) >= self.fail_at:
            raise self.error
        return {doi: self.known[doi] for doi in dois if doi in self.known}


class FakePool:
    def __init__(self, *lookups: FakeLookup, skipped: Mapping[str, str] | None = None) -> None:
        self.lookups = {lookup.name: lookup for lookup in lookups}
        self.skipped_lookups = dict(skipped or {})
        self.kinds: list[Collection[PoolKind]] = []

    def lookup_timeout(self, name: str) -> float:
        return 0.1


async def run(pool: FakePool, papers: tuple[Paper, ...] = PAPERS) -> EnrichOutput:
    @asynccontextmanager
    async def opened() -> AsyncIterator[SourcePool]:
        yield pool  # type: ignore[misc]  # only the lookup side is used

    def factory(kinds: Collection[PoolKind]) -> AbstractAsyncContextManager[SourcePool]:
        pool.kinds.append(kinds)
        return opened()

    output = await AbstractLookup(AgentDeps(settings=SETTINGS, sources=factory))(
        EnrichInput(papers=papers)
    )
    assert isinstance(output, EnrichOutput)
    return output


async def test_batches_then_the_next_lookup_for_what_is_missing() -> None:
    first = FakeLookup("first", {0: "A0", 3: "A3"})
    second = FakeLookup("second", {0: "other", 4: "A4"})
    pool = FakePool(first, second, skipped={"third": "needs SOME_KEY in .env"})
    output = await run(pool)
    assert first.calls == [["0", "1"], ["2", "3"], ["4"]]
    assert second.calls == [["1", "2"], ["4"]]
    assert output.abstracts == {
        "doi:10.5555/p.0": "A0",
        "doi:10.5555/p.3": "A3",
        "doi:10.5555/p.4": "A4",
    }
    assert output.notes == ("third: skipped, needs SOME_KEY in .env",)
    assert pool.kinds == [ABSTRACTS]


async def test_a_failure_keeps_earlier_batches_and_moves_on() -> None:
    first = FakeLookup("first", {0: "A0", 3: "A3"}, fail_at=2)
    second = FakeLookup("second", {3: "B3"})
    output = await run(FakePool(first, second))
    assert output.abstracts == {"doi:10.5555/p.0": "A0", "doi:10.5555/p.3": "B3"}
    assert output.notes == ("first: HTTP 429, after 4 attempt(s)",)
    assert len(first.calls) == 2


async def test_crashes_and_timeouts_are_notes() -> None:
    crashed = FakeLookup("crashed", {}, fail_at=1, error=RuntimeError("closed"))
    slow = FakeLookup("slow", {}, delay=1.0)
    output = await run(FakePool(crashed, slow))
    assert output.notes == (
        "crashed: unexpected error (RuntimeError: closed)",
        "slow: timed out after 0.1 s",
    )


async def test_papers_that_cannot_be_looked_up_open_no_server() -> None:
    pool = FakePool(FakeLookup("first", {}))
    no_doi = Paper(ids=PaperIds(arxiv="2501.00309"), title="A preprint")
    has_one = PAPERS[0].model_copy(update={"abstract": "Already here."})
    assert await run(pool, (no_doi, has_one)) == EnrichOutput()
    assert pool.kinds == []


async def test_sources_are_needed() -> None:
    with pytest.raises(AgentDependencyError, match="abstract_lookup"):
        await AbstractLookup(AgentDeps(settings=SETTINGS))(EnrichInput(papers=PAPERS))
