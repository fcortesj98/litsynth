"""Search queries written by an LLM from a research brief, checked in plain Python.

Shared by the search agents that generate queries. The model answers with JSON
(``{"queries": [...]}``) rather than a tool call, so it works the same on any OpenAI-compatible
endpoint, on Ollama and with fake chat models in tests. Whatever the model says, the base query
(`build_query`, the one ``basic_search`` uses) comes first, so a generated search never covers
less than the basic one, and sources limited to one query (``max_queries: 1``) use it.
"""

import json
import logging
import re

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ValidationError

from litsynth.agents.basic_search import build_query
from litsynth.agents.search_runner import unique_queries
from litsynth.core.models import ResearchBrief
from litsynth.llm.prompts import build_messages

logger = logging.getLogger(__name__)

#: Most queries per search, the base query included.
MAX_QUERIES = 5
#: Longer queries are dropped: sources expect a few keywords.
MAX_QUERY_CHARS = 150

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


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
    text = _FENCE.sub("", content.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object in the answer")
    try:
        return QueryPlan.model_validate(json.loads(text[start : end + 1]))
    except (json.JSONDecodeError, ValidationError) as error:
        raise ValueError(f"invalid query list ({error})") from error


def checked_queries(brief: ResearchBrief, generated: list[str]) -> tuple[str, ...]:
    """The base query, then the generated ones: deduplicated, not too long, at most MAX."""
    usable = [q for q in generated if len(" ".join(q.split())) <= MAX_QUERY_CHARS]
    return unique_queries([build_query(brief), *usable])[:MAX_QUERIES]


async def plan_queries(
    llm: BaseChatModel, system: str, brief: ResearchBrief, *, agent: str
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The queries to run and any notes. One model call.

    An answer that is not a valid query list falls back to the base query, with a note. Errors
    from the model call itself (budget, authentication, endpoint down) are raised.
    """
    reply = await llm.ainvoke(build_messages(system, brief_text(brief)))
    try:
        plan = parse_query_plan(reply.text)
    except ValueError as error:
        logger.warning("%s: unusable query list from the model: %s", agent, error)
        note = f"{agent}: the model's queries could not be read, so only the base query was used"
        return checked_queries(brief, []), (note,)
    return checked_queries(brief, plan.queries), ()
