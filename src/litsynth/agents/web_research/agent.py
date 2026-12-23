"""`WebResearch`: one LLM call writes web queries aimed at grey literature (technical reports,
standards, case studies, theses, white papers, lab blogs); then the web sources of
``config/sources.yaml`` are searched with them in plain Python (`run_searches`).

Results become papers marked ``publication_type="web_page"`` unless the source says otherwise,
so screening treats them as low-confidence sources. Results from shadow libraries are dropped.
"""

from litsynth.agents.base import BaseAgent
from litsynth.agents.query_plan import MAX_GENERATED, plan_queries
from litsynth.agents.search_runner import run_searches
from litsynth.agents.stages import SearchInput, SearchOutput
from litsynth.core.errors import AgentDependencyError
from litsynth.core.ids import strip_site_name
from litsynth.core.models import WEB_PAGE
from litsynth.sources.base import WEB

#: Stable, so providers can cache it: nothing run-specific goes here.
SYSTEM_PROMPT = f"""\
You write web search queries to find grey literature for a literature review: technical
reports, standards, industrial case studies, theses, white papers and research lab blogs.
Peer-reviewed papers are found separately.

From the research brief, write {MAX_GENERATED} short web search queries:
- Each query has 3 to 10 words, in English.
- Aim at practical and institutional sources: add words such as "technical report", "case
  study", "white paper", "standard", "thesis" or "industry" where they fit.
- Cover different wordings: synonyms, related method names, and the domain's own terms.
- No quotation marks, site: filters or other search operators.
- If the brief ends with queries already run, write different ones: other synonyms, related
  methods, or narrower sub-topics that those queries miss. Do not just reorder their words.
- Do not add topics the brief excludes.

Answer with JSON only, no other text: {{"queries": ["...", "..."]}}"""


class WebResearch(BaseAgent[SearchInput, SearchOutput]):
    name = "web_research"
    description = "An LLM writes web queries for grey literature; the web sources are searched."
    needs_llm = True

    async def run(self, data: SearchInput) -> SearchOutput:
        if self.deps.sources is None:
            raise AgentDependencyError(f"agent {self.name!r} needs sources but none were injected")
        queries, notes = await plan_queries(
            self.llm,
            SYSTEM_PROMPT,
            data.brief,
            agent=self.name,
            earlier=data.earlier_queries.get(self.name, ()),
        )
        async with self.deps.sources(WEB) as pool:
            results = await run_searches(
                pool, queries, since=data.brief.since, max_results=data.max_results
            )
        papers = tuple(
            paper.model_copy(
                update={
                    "title": strip_site_name(paper.title),
                    "publication_type": paper.publication_type or WEB_PAGE,
                }
            )
            for paper in results.papers
        )
        return SearchOutput(papers=papers, notes=(*notes, *results.notes), queries=results.queries)
