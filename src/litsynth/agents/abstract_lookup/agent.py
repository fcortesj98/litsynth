"""`AbstractLookup`: abstracts for papers that a search returned without one, no LLM.

The lookups of ``config/sources.yaml`` are tried in order, each for the papers still without an
abstract. A lookup that fails keeps what it found so far, adds a note, and never stops the run.
"""

import asyncio
import logging

from litsynth.agents.base import BaseAgent
from litsynth.agents.stages import EnrichInput, EnrichOutput
from litsynth.core.errors import AgentDependencyError, SourceError
from litsynth.sources.base import ABSTRACTS, DoiLookup, SourcePool

logger = logging.getLogger(__name__)


class AbstractLookup(BaseAgent[EnrichInput, EnrichOutput]):
    name = "abstract_lookup"
    description = "Looks up missing abstracts by DOI in config/sources.yaml's lookups; no LLM."

    async def run(self, data: EnrichInput) -> EnrichOutput:
        if self.deps.sources is None:
            raise AgentDependencyError(f"agent {self.name!r} needs sources but none were injected")
        keys = {p.ids.doi: p.key for p in data.papers if p.ids.doi and not p.abstract}
        if not keys:
            return EnrichOutput()
        found: dict[str, str] = {}
        async with self.deps.sources(ABSTRACTS) as pool:
            notes = [f"{name}: skipped, {why}" for name, why in pool.skipped_lookups.items()]
            for lookup in pool.lookups.values():
                missing = [doi for doi in keys if doi not in found]
                problem = await _look_up(pool, lookup, missing, found)
                if problem:
                    logger.warning("abstract lookup %r failed: %s", lookup.name, problem)
                    notes.append(f"{lookup.name}: {problem}")
        return EnrichOutput(
            abstracts={keys[doi]: abstract for doi, abstract in found.items()}, notes=tuple(notes)
        )


async def _look_up(
    pool: SourcePool, lookup: DoiLookup, dois: list[str], found: dict[str, str]
) -> str | None:
    """Add to ``found`` batch by batch; return why it stopped early, if it did."""
    limit = pool.lookup_timeout(lookup.name)
    try:
        async with asyncio.timeout(limit):
            for start in range(0, len(dois), lookup.batch_size):
                found.update(await lookup.find(dois[start : start + lookup.batch_size]))
    except TimeoutError:
        return f"timed out after {limit:g} s"
    except SourceError as error:
        return error.detail
    except Exception as error:  # a crashed server only ends this lookup
        return f"unexpected error ({type(error).__name__}: {error})"
    return None
