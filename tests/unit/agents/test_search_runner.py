"""`run_searches` with fake sources: queries per source, limits, concurrency and failures."""

import asyncio
import time
from datetime import date

import pytest

from litsynth.agents.search_runner import run_searches, unique_queries
from litsynth.core.errors import SearchError, SourceError
from litsynth.core.models import Paper, PaperIds
from litsynth.sources.base import SourceQuery
from litsynth.testing.sources import Behaviour, FakeSourcePool, raising, returning

SINCE = date(2023, 1, 1)


def paper(source: str, n: int = 0) -> Paper:
    return Paper(
        ids=PaperIds(doi=f"10.5555/{source}.{n}"), title=f"{source} paper {n}", sources=(source,)
    )


def by_query(answers: dict[str, Behaviour]) -> Behaviour:
    async def search(query: SourceQuery) -> list[Paper]:
        return await answers[query.text](query)

    return search


def test_unique_queries() -> None:
    assert unique_queries([" RAG  maintenance ", "", "rag maintenance", "Digital twin"]) == (
        "RAG maintenance",
        "Digital twin",
    )


async def test_queries_are_needed() -> None:
    with pytest.raises(ValueError, match="at least one"):
        await run_searches(FakeSourcePool({}), [" "], since=None, max_results=10)


# --- queries per source ----------------------------------------------------------------------


async def test_every_query_on_every_source_with_the_limit_split() -> None:
    pool = FakeSourcePool(
        {"a": returning(paper("a")), "scholar": returning(paper("scholar"))},
        max_queries={"scholar": 1},
    )
    results = await run_searches(pool, ["q1", "q2", "q3", "q1"], since=SINCE, max_results=50)
    assert results.queries == ("q1", "q2", "q3")
    assert [q.text for q in pool.sources["a"].queries] == ["q1", "q2", "q3"]
    assert {q.limit for q in pool.sources["a"].queries} == {17}
    assert pool.sources["scholar"].queries == [SourceQuery(text="q1", since=SINCE, limit=50)]
    assert [p.title for p in results.papers] == ["a paper 0"] * 3 + ["scholar paper 0"]
    assert results.notes == ()


async def test_limit_is_capped_at_the_source_maximum() -> None:
    pool = FakeSourcePool({"a": returning()})
    await run_searches(pool, ["q"], since=None, max_results=500)
    assert pool.sources["a"].queries[0].limit == 200


async def test_sources_and_queries_run_concurrently() -> None:
    pool = FakeSourcePool({name: returning(paper(name), delay=0.2) for name in "abcd"})
    start = time.perf_counter()
    results = await run_searches(pool, ["q1", "q2"], since=None, max_results=10)
    assert len(results.papers) == 8
    assert time.perf_counter() - start < 0.6


# --- notes -----------------------------------------------------------------------------------


async def test_notes_in_order_failed_partial_skipped_empty() -> None:
    pool = FakeSourcePool(
        {
            "a": returning(paper("a")),
            "b": by_query(
                {"q1": returning(paper("b")), "q2": raising(SourceError("b", "HTTP 400"))}
            ),
            "c": returning(),
            "d": raising(SourceError("d", "down")),
            "e": raising(SourceError("e", "down")),
        },
        skipped={"scholar": "needs SERPAPI_API_KEY in .env"},
        max_queries={"d": 1},
    )
    results = await run_searches(pool, ["q1", "q2"], since=None, max_results=10)
    assert results.notes == (
        "d: down",
        "e: all 2 queries failed (down)",
        "b: 1 of 2 queries failed (HTTP 400)",
        "scholar: skipped, needs SERPAPI_API_KEY in .env",
        "c: no results",
    )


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
    pool = FakeSourcePool({"a": returning(paper("a")), "b": behaviour}, timeout=0.1)
    results = await run_searches(pool, ["q"], since=None, max_results=10)
    assert [p.title for p in results.papers] == ["a paper 0"]
    assert results.notes == (note,)


async def test_empty_answers_of_sources_that_hide_errors_say_so() -> None:
    pool = FakeSourcePool({"a": returning(), "b": returning()}, hides_errors=["b"])
    results = await run_searches(pool, ["q"], since=None, max_results=10)
    assert results.notes == ("a: no results", "b: no results (the server may hide errors)")


# --- when nothing can be searched ------------------------------------------------------------


async def test_every_source_failing_stops_the_search() -> None:
    pool = FakeSourcePool(
        {"a": raising(SourceError("a", "down")), "b": raising(RuntimeError("boom"))},
        skipped={"scholar": "needs SERPAPI_API_KEY in .env"},
    )
    with pytest.raises(SearchError, match=r"a: down; b: unexpected error .*; scholar: skipped"):
        await run_searches(pool, ["q"], since=None, max_results=10)


async def test_no_enabled_source_stops_the_search() -> None:
    with pytest.raises(SearchError, match="no source is enabled"):
        await run_searches(FakeSourcePool({}), ["q"], since=None, max_results=10)


async def test_cancellation_is_not_swallowed() -> None:
    pool = FakeSourcePool({"a": raising(asyncio.CancelledError())})
    with pytest.raises(asyncio.CancelledError):
        await run_searches(pool, ["q"], since=None, max_results=10)


async def test_results_from_shadow_libraries_are_dropped() -> None:
    shadow = Paper(title="A copy", url="https://sci-hub.se/10.5555/a.0", sources=("web",))
    page = Paper(title="A page", url="https://example.org/a", sources=("web",))
    pool = FakeSourcePool({"web": returning(page, shadow), "empty": returning()})
    results = await run_searches(pool, ["rag"], since=None, max_results=10)
    assert results.papers == (page,)
    assert results.notes == ("web: 1 results from blocked sites dropped", "empty: no results")


async def test_queries_no_source_ran_are_not_reported() -> None:
    pool = FakeSourcePool({"a": returning(), "b": returning()}, max_queries={"a": 1, "b": 2})
    results = await run_searches(pool, ["q1", "q2", "q3"], since=None, max_results=10)
    assert results.queries == ("q1", "q2")
