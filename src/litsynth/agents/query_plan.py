"""Search queries written by an LLM from a research brief, checked in plain Python.

Shared by the search agents that generate queries. The model answers with JSON
(``{"queries": [...]}``) rather than a tool call, so it works the same on any OpenAI-compatible
endpoint, on Ollama and with fake chat models in tests. Whatever the model says, the base query
(`build_query`, the one ``basic_search`` uses) comes first, so a generated search never covers
less than the basic one, and sources limited to one query (``max_queries: 1``) use it.

Once an agent has run queries for a brief, later runs ask the model for different ones and put
those first, so the limited sources search with new wording.
"""

import logging
from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ValidationError

from litsynth.agents.basic_search import build_query
from litsynth.agents.search_runner import unique_queries
from litsynth.core.models import ResearchBrief
from litsynth.llm.answers import json_object
from litsynth.llm.prompts import build_messages

logger = logging.getLogger(__name__)

#: Most queries used from the model's answer, on top of the built-in ones.
MAX_GENERATED = 4
#: Most earlier queries shown to the model, the latest ones.
MAX_EARLIER = 40
#: Longer queries are dropped: sources expect a few keywords.
MAX_QUERY_CHARS = 150


class QueryPlan(BaseModel):
    """The model's answer."""

    queries: list[str]


def brief_text(brief: ResearchBrief) -> str:
    """The brief as the user part of the prompt (only the fields that are set)."""
    lines = [f"Research question: {brief.question}"]
    if brief.subject:
        lines.append(f"Subject: {brief.subject}")
    if brief.domain:
        lines.append(f"Domain: {brief.domain}")
    if brief.inclusion:
        lines.append("Include: " + "; ".join(brief.inclusion))
    if brief.exclusion:
        lines.append("Exclude: " + "; ".join(brief.exclusion))
    if brief.since:
        lines.append(f"Published since: {brief.since:%Y-%m-%d}")
    return "\n".join(lines)


def parse_query_plan(content: str) -> QueryPlan:
    """The JSON object in ``content``, allowing code fences or text around it."""
    data = json_object(content)
    try:
        return QueryPlan.model_validate(data)
    except ValidationError as error:
        raise ValueError(f"invalid query list ({error})") from error


def checked_queries(
    brief: ResearchBrief,
    generated: Sequence[str],
    *,
    built_in: Sequence[str] = (),
    earlier: Sequence[str] = (),
) -> tuple[str, ...]:
    """The base query, the agent's ``built_in`` ones, then at most `MAX_GENERATED` generated ones.

    Duplicates are dropped, and so are generated queries that are too long or that ``earlier``
    runs used. If there were earlier runs, the generated queries come first.
    """
    first = unique_queries([build_query(brief), *built_in])
    usable = [q for q in generated if len(" ".join(q.split())) <= MAX_QUERY_CHARS]
    known = len(unique_queries([*first, *earlier]))
    new = unique_queries([*first, *earlier, *usable])[known:][:MAX_GENERATED]
    return (*new, *first) if earlier else (*first, *new)


def earlier_text(earlier: Sequence[str]) -> str:
    """The part of the prompt that lists the queries of earlier runs, or an empty string."""
    if not earlier:
        return ""
    lines = [f"- {query}" for query in earlier[-MAX_EARLIER:]]
    return "\n\nQueries already run:\n" + "\n".join(lines)


async def plan_queries(
    llm: BaseChatModel,
    system: str,
    brief: ResearchBrief,
    *,
    agent: str,
    built_in: Sequence[str] = (),
    earlier: Sequence[str] = (),
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The queries to run and any notes. One model call.

    ``earlier`` are the queries this agent already ran for the brief. An answer that is not a
    valid query list, or has nothing new, falls back to the built-in queries, with a note.
    Errors from the model call itself (budget, authentication, endpoint down) are raised.
    """
    reply = await llm.ainvoke(build_messages(system, brief_text(brief) + earlier_text(earlier)))
    try:
        plan = parse_query_plan(reply.text)
    except ValueError as error:
        logger.warning("%s: unusable query list from the model: %s", agent, error)
        note = (
            f"{agent}: the model's queries could not be read, so only the built-in ones were used"
        )
        return checked_queries(brief, [], built_in=built_in), (note,)
    queries = checked_queries(brief, plan.queries, built_in=built_in, earlier=earlier)
    if earlier and queries == checked_queries(brief, [], built_in=built_in):
        return queries, (
            f"{agent}: the model had no new query, so only the built-in ones were used",
        )
    return queries, ()
