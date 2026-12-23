"""`McpRetrieve`: each shortlisted paper's full text through the configured routes, no LLM.

For each paper the routes of ``config/sources.yaml`` are tried in order, skipping those that
need an identifier the paper lacks; the first one that returns text wins. Papers run
concurrently, a few at a time, each under a total time limit. A paper that no route can serve
is returned as ``unavailable`` with a note saying why; the pipeline then keeps its abstract.
"""

import asyncio
import logging

from litsynth.agents.base import BaseAgent
from litsynth.agents.stages import RetrieveInput, RetrieveOutput
from litsynth.core.errors import AgentDependencyError, SourceError
from litsynth.core.models import Document, Paper
from litsynth.sources.base import FULLTEXT, SourcePool

logger = logging.getLogger(__name__)

#: Papers fetched at the same time; routes also have their own rate limits.
MAX_CONCURRENT_PAPERS = 4
#: Longest time spent on one paper, all routes included.
PAPER_TIMEOUT_SECONDS = 180.0
#: Longest reason kept per route in a note.
_REASON_CHARS = 120


class McpRetrieve(BaseAgent[RetrieveInput, RetrieveOutput]):
    name = "mcp_retrieve"
    description = "Gets each paper's full text through the routes in config/sources.yaml; no LLM."

    async def run(self, data: RetrieveInput) -> RetrieveOutput:
        if self.deps.sources is None:
            raise AgentDependencyError(f"agent {self.name!r} needs sources but none were injected")
        if not data.papers:
            return RetrieveOutput()
        async with self.deps.sources(FULLTEXT) as pool:
            limit = asyncio.Semaphore(MAX_CONCURRENT_PAPERS)
            results = await asyncio.gather(*(_retrieve(pool, p, limit) for p in data.papers))
            skipped = [f"{name}: skipped, {why}" for name, why in pool.skipped_routes.items()]
        documents = tuple(document for document, _ in results)
        notes = (*skipped, *(note for _, note in results if note))
        return RetrieveOutput(documents=documents, notes=notes)


async def _retrieve(
    pool: SourcePool, paper: Paper, limit: asyncio.Semaphore
) -> tuple[Document, str | None]:
    """The paper's document, and a note when it has no full text. Raises only on cancel."""
    problems: list[str] = []
    async with limit:
        try:
            async with asyncio.timeout(PAPER_TIMEOUT_SECONDS):
                for name, route in pool.routes.items():
                    if not route.accepts(paper.ids):
                        continue
                    seconds = pool.route_timeout(name)
                    try:
                        async with asyncio.timeout(seconds):
                            parsed = await route.fetch(paper.ids)
                    except TimeoutError:
                        problems.append(f"{name}: timed out after {seconds:g} s")
                    except SourceError as error:
                        problems.append(f"{name}: {error.detail[:_REASON_CHARS]}")
                    except Exception as error:  # a crashed server only fails this route
                        problems.append(f"{name}: unexpected error ({type(error).__name__})")
                    else:
                        return Document(
                            paper_key=paper.key,
                            status="full_text",
                            text=parsed.text,
                            route=name,
                            sections=parsed.sections,
                            page_starts=parsed.page_starts,
                        ), None
        except TimeoutError:
            problems.append(f"stopped after {PAPER_TIMEOUT_SECONDS:g} s")
    reasons = "; ".join(problems) or "no route for its identifiers"
    logger.info("no full text for %s: %s", paper.key, reasons)
    return Document(paper_key=paper.key, status="unavailable"), f"{paper.key}: {reasons}"
