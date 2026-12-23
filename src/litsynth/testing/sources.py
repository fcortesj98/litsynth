"""Fake sources and pools for testing search agents without servers or network."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from litsynth.core.models import Paper
from litsynth.sources.base import PoolKind, SourcePool, SourcePoolFactory, SourceQuery

#: What a fake source does with a query.
Behaviour = Callable[[SourceQuery], Awaitable[list[Paper]]]


def returning(*papers: Paper, delay: float = 0.0) -> Behaviour:
    """A source that returns ``papers`` for every query, after ``delay`` seconds."""

    async def search(query: SourceQuery) -> list[Paper]:
        await asyncio.sleep(delay)
        return list(papers)

    return search


def raising(error: BaseException) -> Behaviour:
    """A source that raises ``error`` for every query."""

    async def search(query: SourceQuery) -> list[Paper]:
        raise error

    return search


class FakeSource:
    """Records the queries it receives and answers with its behaviour."""

    def __init__(self, name: str, behaviour: Behaviour) -> None:
        self.name = name
        self.behaviour = behaviour
        self.queries: list[SourceQuery] = []

    async def search(self, query: SourceQuery) -> list[Paper]:
        self.queries.append(query)
        return await self.behaviour(query)


class FakeSourcePool:
    """The search side of a `SourcePool`, with fake sources. ``factory()`` opens it."""

    def __init__(
        self,
        sources: Mapping[str, Behaviour],
        *,
        skipped: Mapping[str, str] | None = None,
        timeout: float = 5.0,
        max_queries: Mapping[str, int] | None = None,
        hides_errors: Collection[str] = (),
    ) -> None:
        self.sources = {name: FakeSource(name, b) for name, b in sources.items()}
        self.skipped = dict(skipped or {})
        self.timeout = timeout
        self.query_limits = dict(max_queries or {})
        self.error_hiders = frozenset(hides_errors)
        self.kinds: list[Collection[PoolKind]] = []
        self.closed = False

    def total_timeout(self, name: str) -> float:
        return self.timeout

    def max_queries(self, name: str) -> int | None:
        return self.query_limits.get(name)

    def hides_errors(self, name: str) -> bool:
        return name in self.error_hiders

    def factory(self) -> SourcePoolFactory:
        """A factory that records the kinds asked for and opens this pool."""

        @asynccontextmanager
        async def open_pool() -> AsyncIterator[SourcePool]:
            try:
                yield self  # type: ignore[misc]  # routes are not used by search agents
            finally:
                self.closed = True

        def open_kinds(kinds: Collection[PoolKind]) -> AbstractAsyncContextManager[SourcePool]:
            self.kinds.append(kinds)
            return open_pool()

        return open_kinds
