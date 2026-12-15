"""`BasicSearch`: one query, every enabled source at once, no LLM.

The searching itself is `run_searches` (``agents/search_runner.py``): a slow, failing or
crashed source only removes its own results, and the search fails only if no source could be
searched.
"""

from litsynth.agents.base import BaseAgent
from litsynth.agents.search_runner import run_searches
from litsynth.agents.stages import SearchInput, SearchOutput
from litsynth.core.errors import AgentDependencyError
from litsynth.core.models import ResearchBrief
from litsynth.sources.base import SEARCH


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
        async with self.deps.sources(SEARCH) as pool:
            results = await run_searches(
                pool,
                [build_query(data.brief)],
                since=data.brief.since,
                max_results=data.max_results,
            )
        return SearchOutput(papers=results.papers, notes=results.notes, queries=results.queries)
