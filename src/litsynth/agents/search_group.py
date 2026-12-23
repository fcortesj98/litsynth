"""`SearchGroup`: several search agents run together as the search stage, results merged.

Used when ``config/pipeline.yaml`` lists several agents for ``search``, e.g.
``search: [llm_search, web_research]``. Papers, notes and queries are concatenated (the
dedupe node merges duplicate papers). One agent failing only adds a note; the group fails
only if every agent fails. A budget stop or an authentication failure is never swallowed.
"""

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from pydantic import BaseModel

from litsynth.agents.base import Agent
from litsynth.agents.stages import SearchInput, SearchOutput
from litsynth.core.errors import BudgetExceededError, LLMAuthenticationError, SearchError

#: Errors that end the run however many agents are left.
_FATAL = (BudgetExceededError, LLMAuthenticationError)


class SearchGroup:
    """Looks like one search agent to the graph."""

    name: ClassVar[str] = "search_group"
    description: ClassVar[str] = "Runs several search agents together and merges their results."
    input_model: ClassVar[type[BaseModel]] = SearchInput
    output_model: ClassVar[type[BaseModel]] = SearchOutput
    needs_llm: ClassVar[bool] = False

    def __init__(self, agents: Sequence[Agent]) -> None:
        if len(agents) < 2:
            raise ValueError("a search group needs at least two agents")
        self.agents = tuple(agents)

    async def __call__(self, data: BaseModel | Mapping[str, Any]) -> SearchOutput:
        outcomes = await asyncio.gather(
            *(agent(data) for agent in self.agents), return_exceptions=True
        )
        for outcome in outcomes:
            if isinstance(outcome, _FATAL) or not isinstance(outcome, Exception | BaseModel):
                raise outcome  # budget, authentication, or cancellation
        papers: list[Any] = []
        notes: list[str] = []
        queries: dict[str, tuple[str, ...]] = {}
        failures: list[str] = []
        for agent, outcome in zip(self.agents, outcomes, strict=True):
            if isinstance(outcome, Exception):
                failures.append(f"{agent.name}: failed ({outcome})")
                continue
            assert isinstance(outcome, SearchOutput)  # noqa: S101 - checked by check_pipeline
            papers.extend(outcome.papers)
            notes.extend(outcome.notes)
            queries[agent.name] = outcome.queries
        if len(failures) == len(self.agents):
            raise SearchError("every search agent failed: " + "; ".join(failures))
        return SearchOutput(
            papers=tuple(papers),
            notes=(*failures, *notes),
            queries=tuple(f"{name}: {query}" for name, texts in queries.items() for query in texts),
            queries_by_agent=queries,
        )
