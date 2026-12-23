"""The interface every scholarly source implements, whatever it is backed by.

A source is either a direct HTTP client (``litsynth.sources.clients``) or a third-party MCP
server declared in ``config/sources.yaml``. Both return `Paper` records. See
``docs/adr/0009-source-layer.md``.
"""

from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import date
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from litsynth.core.models import Paper, PaperIds, ParsedText


class SourceQuery(BaseModel):
    """One search request, as every source receives it."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    text: str = Field(min_length=1, description="Free-text query.")
    since: date | None = Field(
        default=None, description="Only works published on or after this date, if supported."
    )
    limit: int = Field(default=25, ge=1, le=200, description="Most results to return.")


@runtime_checkable
class Source(Protocol):
    """A searchable source. Raises `SourceError` when it cannot answer."""

    name: str

    async def search(self, query: SourceQuery) -> list[Paper]: ...


class FulltextRoute(Protocol):
    """A way to get a paper's full text. Raises `SourceError` when it has none."""

    name: str

    def accepts(self, ids: PaperIds) -> bool:
        """Whether this route can be tried for a paper with ``ids``."""
        ...

    async def fetch(self, ids: PaperIds) -> ParsedText: ...


class DoiLookup(Protocol):
    """A way to get abstracts by DOI. Raises `SourceError` when it cannot answer."""

    name: str
    batch_size: int

    async def find(self, dois: Sequence[str]) -> dict[str, str]:
        """Abstracts by DOI, for those of ``dois`` that have one. At most `batch_size` DOIs."""
        ...


#: What a pool opens: scholarly search sources, full-text routes, web search sources, lookups.
PoolKind = Literal["search", "fulltext", "web", "abstracts"]
SEARCH: tuple[PoolKind, ...] = ("search",)
FULLTEXT: tuple[PoolKind, ...] = ("fulltext",)
WEB: tuple[PoolKind, ...] = ("web",)
ABSTRACTS: tuple[PoolKind, ...] = ("abstracts",)


class SourcePool(Protocol):
    """Sources, full-text routes and lookups, open for the duration of an ``async with`` block."""

    @property
    def sources(self) -> Mapping[str, Source]:
        """The enabled sources, in configuration order."""
        ...

    @property
    def skipped(self) -> Mapping[str, str]:
        """Sources left out, with the reason (e.g. a missing API key)."""
        ...

    def total_timeout(self, name: str) -> float:
        """Longest one search of source ``name`` may take, retries included."""
        ...

    def max_queries(self, name: str) -> int | None:
        """Most queries source ``name`` runs per search, or None for all."""
        ...

    def hides_errors(self, name: str) -> bool:
        """Whether an empty answer from source ``name`` may be a failure it does not report."""
        ...

    @property
    def routes(self) -> Mapping[str, FulltextRoute]:
        """The enabled full-text routes, in the order they are tried."""
        ...

    @property
    def skipped_routes(self) -> Mapping[str, str]:
        """Routes left out, with the reason (e.g. a missing API key)."""
        ...

    def route_timeout(self, name: str) -> float:
        """Longest one fetch through route ``name`` may take, retries included."""
        ...

    @property
    def lookups(self) -> Mapping[str, DoiLookup]:
        """The enabled abstract lookups, in the order they are tried."""
        ...

    @property
    def skipped_lookups(self) -> Mapping[str, str]:
        """Lookups left out, with the reason (e.g. a missing API key)."""
        ...

    def lookup_timeout(self, name: str) -> float:
        """Longest lookup ``name`` may take, all batches and retries included."""
        ...


#: Opens a fresh `SourcePool` with the given kinds; injected into agents through `AgentDeps`.
SourcePoolFactory = Callable[[Collection[PoolKind]], AbstractAsyncContextManager[SourcePool]]
