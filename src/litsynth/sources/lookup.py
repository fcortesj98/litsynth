"""Abstract lookups: abstracts for known DOIs, through a search tool that can filter by DOI.

Some search sources (mainly Crossref) return papers without an abstract. A lookup asks another
source for the same DOIs, a batch at a time. See ``docs/adr/0016-abstract-lookup.md``.
"""

import asyncio
import random
from collections.abc import Callable, Sequence

from litsynth.core.errors import SourceError
from litsynth.sources.calls import ToolSession, call_tool
from litsynth.sources.config import LookupConfig
from litsynth.sources.http import RateLimiter, Sleep
from litsynth.sources.parsing import ToolResultError, extract_records, parse_records
from litsynth.sources.templates import fill

#: Joins the DOIs of a batch in the ``{dois}`` placeholder ("or" in OpenAlex filters).
DOI_SEPARATOR = "|"
#: Characters that end or split a filter value: a DOI holding one cannot be looked up.
_UNSAFE = frozenset(DOI_SEPARATOR + ",")


class McpLookup:
    """A lookup backed by one tool of an MCP server session."""

    def __init__(
        self,
        name: str,
        config: LookupConfig,
        session: ToolSession,
        *,
        limiter: RateLimiter | None = None,
        sleep: Sleep = asyncio.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self.name = name
        self.config = config
        self.batch_size = config.batch_size
        self.session = session
        self.limiter = limiter or RateLimiter(config.rate_per_second, sleep=sleep)
        self._sleep = sleep
        self._jitter = jitter

    async def find(self, dois: Sequence[str]) -> dict[str, str]:
        """Abstracts by DOI, for those of ``dois`` that have one. At most `batch_size` DOIs."""
        safe = [doi for doi in dois if not _UNSAFE & set(doi)]
        if not safe:
            return {}
        result = await call_tool(
            self.session,
            self.name,
            self.config.tool,
            fill(self.config.arguments, {"dois": DOI_SEPARATOR.join(safe)}),
            self.config,
            limiter=self.limiter,
            sleep=self._sleep,
            jitter=self._jitter,
        )
        try:
            records = extract_records(result)
        except ToolResultError as error:
            raise SourceError(self.name, str(error)) from error
        wanted = set(safe)
        papers = parse_records(records, source=self.name)
        return {p.ids.doi: p.abstract for p in papers if p.ids.doi in wanted and p.abstract}


class UnavailableLookup:
    """A configured lookup that cannot be used; every call raises `SourceError`."""

    def __init__(self, name: str, config: LookupConfig, reason: str) -> None:
        self.name = name
        self.batch_size = config.batch_size
        self.reason = reason

    async def find(self, dois: Sequence[str]) -> dict[str, str]:
        raise SourceError(self.name, self.reason)
