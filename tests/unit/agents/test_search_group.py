"""`SearchGroup`: several search agents as one stage, merged, failing only if all fail."""

import asyncio
import time
from decimal import Decimal

import pytest

from litsynth.agents.base import AgentDeps, BaseAgent
from litsynth.agents.search_group import SearchGroup
from litsynth.agents.stages import SearchInput, SearchOutput
from litsynth.core.errors import BudgetExceededError, SearchError
from litsynth.core.models import Paper, ResearchBrief
from litsynth.core.settings import Settings

INPUT = SearchInput(brief=ResearchBrief(question="q"))


def search_agent(
    name: str, outcome: SearchOutput | BaseException, delay: float = 0.0
) -> BaseAgent[SearchInput, SearchOutput]:
    class Agent(BaseAgent[SearchInput, SearchOutput]):
        description = "test"

        async def run(self, data: SearchInput) -> SearchOutput:
            await asyncio.sleep(delay)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

    Agent.name = name
    return Agent(AgentDeps(settings=Settings(_env_file=None)))


def output(title: str, *queries: str, notes: tuple[str, ...] = ()) -> SearchOutput:
    return SearchOutput(papers=(Paper(title=title),), notes=notes, queries=queries)


async def test_results_are_merged_in_agent_order() -> None:
    group = SearchGroup(
        [
            search_agent("scholarly", output("A", "q1", "q2", notes=("crossref: down",)), 0.05),
            search_agent("web", output("B", "w1")),
        ]
    )
    merged = await group(INPUT)
    assert [p.title for p in merged.papers] == ["A", "B"]
    assert merged.notes == ("crossref: down",)
    assert merged.queries == ("scholarly: q1", "scholarly: q2", "web: w1")
    assert merged.queries_by_agent == {"scholarly": ("q1", "q2"), "web": ("w1",)}


async def test_agents_run_concurrently() -> None:
    group = SearchGroup([search_agent(n, output(n), 0.2) for n in ("a", "b", "c")])
    start = time.perf_counter()
    await group(INPUT)
    assert time.perf_counter() - start < 0.5


async def test_a_failing_agent_becomes_a_note() -> None:
    group = SearchGroup(
        [
            search_agent("scholarly", output("A", "q")),
            search_agent("web", SearchError("no source could be searched (tavily: down)")),
        ]
    )
    merged = await group(INPUT)
    assert [p.title for p in merged.papers] == ["A"]
    assert merged.notes == ("web: failed (no source could be searched (tavily: down))",)


async def test_every_agent_failing_fails_the_search() -> None:
    group = SearchGroup(
        [search_agent("a", SearchError("down")), search_agent("b", RuntimeError("bug"))]
    )
    with pytest.raises(SearchError, match=r"every search agent failed: a: failed \(down\); b: "):
        await group(INPUT)


@pytest.mark.parametrize(
    "error",
    [BudgetExceededError(Decimal(1), Decimal("1.2"), "llm_search"), asyncio.CancelledError()],
    ids=["budget", "cancelled"],
)
async def test_budget_stop_and_cancellation_are_not_swallowed(error: BaseException) -> None:
    group = SearchGroup([search_agent("a", output("A")), search_agent("b", error)])
    with pytest.raises(type(error)):
        await group(INPUT)


def test_needs_two_agents() -> None:
    with pytest.raises(ValueError, match="at least two"):
        SearchGroup([search_agent("a", output("A"))])
