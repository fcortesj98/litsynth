"""Running several queries on every source of a pool, for the search agents. No LLM.

Each (source, query) pair runs in its own task under the source's total time limit, so a slow,
failing or crashed source only loses its own results. A source runs at most its configured
number of queries (``max_queries``, e.g. 1 for paid sources), always starting with the first,
and its result limit is split across them. Results linking to shadow libraries are dropped
(`is_denied_url`). The search fails only if no source could be searched.
"""

import asyncio
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from litsynth.core.errors import SearchError, SourceError
from litsynth.core.models import Paper
from litsynth.sources.base import SourcePool, SourceQuery
from litsynth.sources.safety import is_denied_url

logger = logging.getLogger(__name__)

#: SourceQuery accepts at most this many results per call.
MAX_PER_SOURCE = 200


@dataclass(frozen=True)
class SearchResults:
    papers: tuple[Paper, ...]
    #: Sources that failed (fully or for some queries), were skipped or found nothing.
    notes: tuple[str, ...]
    #: The queries run, in order; each source ran a prefix of them.
    queries: tuple[str, ...]
    #: The notes about sources that failed: papers may be missing because of them.
    failures: tuple[str, ...] = ()


def unique_queries(queries: Sequence[str]) -> tuple[str, ...]:
    """Queries with whitespace normalized, empty and case-insensitive duplicates dropped."""
    seen: set[str] = set()
    result: list[str] = []
    for query in queries:
        text = " ".join(query.split())
        if text and text.casefold() not in seen:
            seen.add(text.casefold())
            result.append(text)
    return tuple(result)


async def run_searches(
    pool: SourcePool, queries: Sequence[str], *, since: date | None, max_results: int
) -> SearchResults:
    """Search every source of ``pool`` with its share of ``queries``."""
    texts = unique_queries(queries)
    if not texts:
        raise ValueError("at least one non-empty query is required")
    plan = {name: _queries_for(pool, name, texts, since, max_results) for name in pool.sources}
    pairs = [(name, query) for name, source_queries in plan.items() for query in source_queries]
    outcomes = await asyncio.gather(*(_search_one(pool, name, query) for name, query in pairs))
    by_source: dict[str, list[list[Paper] | str]] = {name: [] for name in plan}
    for (name, _), outcome in zip(pairs, outcomes, strict=True):
        by_source[name].append(outcome)

    papers: list[Paper] = []
    failed: list[str] = []
    partial: list[str] = []
    empty: list[str] = []
    blocked: list[str] = []
    for name, results in by_source.items():
        problems = [r for r in results if isinstance(r, str)]
        returned = [paper for r in results if not isinstance(r, str) for paper in r]
        found = [paper for paper in returned if not is_denied_url(paper.url)]
        papers.extend(found)
        if len(found) < len(returned):
            blocked.append(
                f"{name}: {len(returned) - len(found)} results from blocked sites dropped"
            )
        if len(problems) == len(results):
            failed.append(_failure(name, problems))
        elif problems:
            partial.append(
                f"{name}: {len(problems)} of {len(results)} queries failed ({problems[0]})"
            )
        elif not found:
            doubt = " (the server may hide errors)" if pool.hides_errors(name) else ""
            empty.append(f"{name}: no results{doubt}")
    skipped = [f"{name}: skipped, {reason}" for name, reason in pool.skipped.items()]
    if len(failed) == len(plan):
        reasons = "; ".join([*failed, *skipped]) or "no source is enabled"
        raise SearchError(f"no source could be searched ({reasons})")
    failures = (*failed, *partial)
    ran = texts[: max(len(source_queries) for source_queries in plan.values())]
    return SearchResults(
        tuple(papers), (*failures, *skipped, *blocked, *empty), ran, failures=failures
    )


def _queries_for(
    pool: SourcePool, name: str, texts: tuple[str, ...], since: date | None, max_results: int
) -> list[SourceQuery]:
    allowed = pool.max_queries(name)
    chosen = texts[:allowed] if allowed is not None else texts
    limit = math.ceil(min(max_results, MAX_PER_SOURCE) / len(chosen))
    return [SourceQuery(text=text, since=since, limit=limit) for text in chosen]


def _failure(name: str, problems: list[str]) -> str:
    if len(problems) == 1:
        return f"{name}: {problems[0]}"
    return f"{name}: all {len(problems)} queries failed ({problems[0]})"


async def _search_one(pool: SourcePool, name: str, query: SourceQuery) -> list[Paper] | str:
    """The source's papers for ``query``, or why it failed. Never raises, except on cancel."""
    limit = pool.total_timeout(name)
    try:
        async with asyncio.timeout(limit):
            return await pool.sources[name].search(query)
    except TimeoutError:
        problem = f"timed out after {limit:g} s"
    except SourceError as error:
        problem = error.detail
    except Exception as error:  # a crashed server or any unexpected failure drops only this call
        problem = f"unexpected error ({type(error).__name__}: {error})"
    logger.warning("source %r failed for query %r: %s", name, query.text, problem)
    return problem
