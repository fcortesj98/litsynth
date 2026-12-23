"""Collect papers to label: ``python -m litsynth.evals.collect --out data/golden/<name>``.

Searches the free scholarly sources with the brief's base query and any ``--query``, without an
LLM, and writes a random sample with empty labels. As in a run, papers the metadata pre-filter
rejects are left out and missing abstracts are looked up by DOI; papers still without one are
left out too, since the eval is about the model's judgement of abstracts.
"""

import argparse
import asyncio
import random
import sys
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

from litsynth.agents.abstract_lookup import AbstractLookup
from litsynth.agents.base import AgentDeps
from litsynth.agents.basic_search import build_query
from litsynth.agents.search_runner import run_searches, unique_queries
from litsynth.agents.stages import EnrichInput
from litsynth.core.brief import load_brief
from litsynth.core.dedupe import deduplicate
from litsynth.core.errors import LitsynthError
from litsynth.core.models import Paper, ResearchBrief
from litsynth.core.settings import Settings, load_settings
from litsynth.evals.golden import PAPERS_FILE, check_new, save_unlabelled
from litsynth.screening.rules import prefilter
from litsynth.sources.base import SEARCH, PoolKind, SourcePoolFactory
from litsynth.sources.config import SourcesConfig
from litsynth.sources.mcp import McpSourcePool

#: Paid per search.
PAID_SOURCES = frozenset({"google_scholar"})


@dataclass(frozen=True)
class Collected:
    papers: list[Paper]
    #: How many papers the sample was drawn from.
    candidates: int
    notes: tuple[str, ...]
    #: Sources that failed for a query: the sample may miss what they would have found.
    failures: tuple[str, ...]


def free_sources(path: Path) -> SourcesConfig:
    config = SourcesConfig.load(path)
    free = {name: s for name, s in config.sources.items() if name not in PAID_SOURCES}
    return config.model_copy(update={"sources": free})


def sample(papers: Sequence[Paper], count: int, seed: int) -> list[Paper]:
    """``count`` random papers; the same ones for the same seed, whatever their order."""
    ordered = sorted(papers, key=lambda paper: paper.key)
    return random.Random(seed).sample(ordered, min(count, len(ordered)))  # noqa: S311


async def collect(
    brief: ResearchBrief,
    sources: SourcePoolFactory,
    settings: Settings,
    queries: Sequence[str],
    *,
    per_query: int,
    count: int,
    seed: int,
) -> Collected:
    """Search ``per_query`` results deep on every source, and sample the papers to judge."""
    found: list[Paper] = []
    notes: list[str] = []
    failures: list[str] = []
    async with sources(SEARCH) as pool:
        # One query at a time: `run_searches` would split the depth across the queries.
        for query in unique_queries([build_query(brief), *queries]):
            results = await run_searches(pool, [query], since=brief.since, max_results=per_query)
            found.extend(results.papers)
            failures.extend(f"{note} [query: {query}]" for note in results.failures)
            others = (note for note in results.notes if note not in results.failures)
            notes.extend(f"{note} [query: {query}]" for note in others)

    candidates = [p for p in deduplicate(found) if prefilter(p, brief) is None]
    missing = tuple(p for p in candidates if not p.abstract)
    lookup = AbstractLookup(AgentDeps(settings=settings, sources=sources))
    enriched = await lookup.run(EnrichInput(papers=missing))
    notes.extend(enriched.notes)
    abstracts = enriched.abstracts
    usable = [
        p if p.abstract else p.model_copy(update={"abstract": abstracts[p.key]})
        for p in candidates
        if p.abstract or p.key in abstracts
    ]
    return Collected(sample(usable, count, seed), len(usable), tuple(notes), tuple(failures))


async def _run(args: argparse.Namespace) -> None:
    brief = load_brief(args.brief)
    check_new(args.out)  # before searching, not only when saving
    config = free_sources(args.sources)

    def sources(kinds: Collection[PoolKind]) -> McpSourcePool:
        return McpSourcePool(config, kinds=kinds)

    result = await collect(
        brief,
        sources,
        load_settings(),
        args.query,
        per_query=args.per_query,
        count=args.count,
        seed=args.seed,
    )
    save_unlabelled(args.out, brief, result.papers)
    for note in result.notes:
        print(note)
    print(
        f"{len(result.papers)} papers to label in {args.out / PAPERS_FILE}, "
        f"drawn at random from {result.candidates}"
    )
    if result.failures:
        print(
            "WARNING: some searches failed, so this set may miss relevant papers. To try again, "
            "collect into a new folder later:",
            *result.failures,
            sep="\n  ",
            file=sys.stderr,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect papers to label for a screening eval.")
    parser.add_argument("--brief", type=Path, default=Path("config/brief.yaml"))
    parser.add_argument("--out", type=Path, required=True, help="new golden set folder")
    parser.add_argument("--query", action="append", default=[], help="extra query (repeatable)")
    parser.add_argument(
        "--per-query", type=int, default=50, help="results per query and source (1-200)"
    )
    parser.add_argument("--count", type=int, default=20, help="papers to label")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sources", type=Path, default=Path("config/sources.yaml"))
    try:
        asyncio.run(_run(parser.parse_args(argv)))
    except LitsynthError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
