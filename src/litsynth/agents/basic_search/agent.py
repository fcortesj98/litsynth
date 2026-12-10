"""`BasicSearch`: one query, every enabled source at once, no LLM.

Each source runs in its own task under its own total time limit, so a slow, failing or crashed
source only removes its own results. The search fails only if no source could be searched.
"""

import asyncio
import logging

from litsynth.agents.base import BaseAgent
from litsynth.agents.stages import SearchInput, SearchOutput
from litsynth.core.errors import AgentDependencyError, SearchError, SourceError
from litsynth.core.models import Paper, ResearchBrief
from litsynth.sources.base import SEARCH, Source, SourcePool, SourceQuery

logger = logging.getLogger(__name__)

#: SourceQuery accepts at most this many results per source.
MAX_PER_SOURCE = 200


def build_query(brief: ResearchBrief) -> str:
    """The brief's subject (or question), plus its domain unless already part of it."""
    text = " ".join(brief.topic.split())
    domain = " ".join((brief.domain or "").split())
    if domain and domain.casefold() not in text.casefold():
        text = f"{text} {domain}"
    return text


class BasicSearch(BaseAgent[SearchInput, SearchOutput]):
    name = "basic_search"
    description = "Searches every enabled source in config/sources.yaml concurrently; no LLM."

    async def run(self, data: SearchInput) -> SearchOutput:
        if self.deps.sources is None:
            raise AgentDependencyError(f"agent {self.name!r} needs sources but none were injected")
        query = SourceQuery(
            text=build_query(data.brief),
            since=data.brief.since,
            limit=min(data.max_results, MAX_PER_SOURCE),
        )
        async with self.deps.sources(SEARCH) as pool:
            names = list(pool.sources)
            outcomes = await asyncio.gather(*(_search_one(pool, name, query) for name in names))
            skipped = dict(pool.skipped)

        papers: list[Paper] = []
        notes: list[str] = []
        failures: list[str] = []
        for name, outcome in zip(names, outcomes, strict=True):
            if isinstance(outcome, str):
                failures.append(f"{name}: {outcome}")
            elif outcome:
                papers.extend(outcome)
            else:
                notes.append(f"{name}: no results")
        skipped_notes = [f"{name}: skipped, {reason}" for name, reason in skipped.items()]
        if len(failures) == len(names):
            reasons = "; ".join([*failures, *skipped_notes]) or "no source is enabled"
            raise SearchError(f"no source could be searched ({reasons})")
        return SearchOutput(papers=tuple(papers), notes=(*failures, *skipped_notes, *notes))


async def _search_one(pool: SourcePool, name: str, query: SourceQuery) -> list[Paper] | str:
    """The source's papers, or why it failed. Never raises, except on cancellation."""
    source: Source = pool.sources[name]
    limit = pool.total_timeout(name)
    try:
        async with asyncio.timeout(limit):
            return await source.search(query)
    except TimeoutError:
        problem = f"timed out after {limit:g} s"
    except SourceError as error:
        problem = error.detail
    except Exception as error:  # a crashed server or any unexpected failure drops only this source
        problem = f"unexpected error ({type(error).__name__}: {error})"
    logger.warning("source %r dropped from this search: %s", name, problem)
    return problem
