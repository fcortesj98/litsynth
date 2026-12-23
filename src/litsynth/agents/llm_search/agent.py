"""`LlmSearch`: one LLM call writes search queries from the brief; then every scholarly source
is searched with them in plain Python (`run_searches`), as ``basic_search`` does with one query.
"""

from litsynth.agents.base import BaseAgent
from litsynth.agents.query_plan import MAX_GENERATED, plan_queries
from litsynth.agents.search_runner import run_searches
from litsynth.agents.stages import SearchInput, SearchOutput
from litsynth.core.errors import AgentDependencyError
from litsynth.core.models import ResearchBrief
from litsynth.sources.base import SEARCH

#: Stable, so providers can cache it: nothing run-specific goes here.
SYSTEM_PROMPT = f"""\
You write search queries for scholarly databases (OpenAlex, Crossref, arXiv, Semantic Scholar,
PubMed, Google Scholar) to find papers for a literature review.

From the research brief, write {MAX_GENERATED} short keyword queries that together find the
relevant papers:
- Each query has 2 to 8 words, in English.
- Cover different wordings of the same idea: synonyms, related method names, acronyms spelled
  out, and the application domain's own terms.
- Combine the method or subject with the domain in most queries.
- No Boolean operators, quotation marks, parentheses or field tags: the databases read queries
  differently.
- A general query for reviews of the subject already runs: do not write another one.
- If the brief ends with queries already run, write different ones: other synonyms, related
  methods, or narrower sub-topics that those queries miss. Do not just reorder their words.
- Do not add topics the brief excludes.

Answer with JSON only, no other text: {{"queries": ["...", "..."]}}"""


def review_query(brief: ResearchBrief) -> str:
    """A query for reviews of the subject (or question). Always run, whatever the model writes.

    Without the domain, so it also finds reviews from neighbouring fields; screening decides
    whether they fit.
    """
    topic = brief.topic.strip().rstrip("?")
    return topic if "review" in topic.casefold().split() else f"{topic} review"


class LlmSearch(BaseAgent[SearchInput, SearchOutput]):
    name = "llm_search"
    description = (
        "An LLM writes several queries from the brief; every scholarly source is searched."
    )
    needs_llm = True

    async def run(self, data: SearchInput) -> SearchOutput:
        if self.deps.sources is None:
            raise AgentDependencyError(f"agent {self.name!r} needs sources but none were injected")
        queries, notes = await plan_queries(
            self.llm,
            SYSTEM_PROMPT,
            data.brief,
            agent=self.name,
            built_in=[review_query(data.brief)],
            earlier=data.earlier_queries.get(self.name, ()),
        )
        async with self.deps.sources(SEARCH) as pool:
            results = await run_searches(
                pool, queries, since=data.brief.since, max_results=data.max_results
            )
        return SearchOutput(
            papers=results.papers, notes=(*notes, *results.notes), queries=results.queries
        )
