"""Collect papers to label: ``python -m litsynth.evals.collect --out data/golden/<name>``.

Searches the free scholarly sources with the brief's base query and any ``--query``, without an
LLM, and writes a random sample with empty labels. Papers without an abstract and those the
metadata pre-filter rejects are left out: the eval is about the model's judgement.
"""

import argparse
import asyncio
import random
import sys
from collections.abc import Sequence
from pathlib import Path

from litsynth.agents.basic_search import build_query
from litsynth.agents.search_runner import run_searches
from litsynth.core.brief import load_brief
from litsynth.core.dedupe import deduplicate
from litsynth.core.errors import LitsynthError
from litsynth.core.models import Paper, ResearchBrief
from litsynth.evals.golden import PAPERS_FILE, check_new, save_unlabelled
from litsynth.screening.rules import prefilter
from litsynth.sources.base import SEARCH, SourcePool
from litsynth.sources.config import SourcesConfig
from litsynth.sources.mcp import McpSourcePool

#: Paid per search.
PAID_SOURCES = frozenset({"google_scholar"})


def free_sources(path: Path) -> SourcesConfig:
    config = SourcesConfig.load(path)
    free = {name: s for name, s in config.sources.items() if name not in PAID_SOURCES}
    return config.model_copy(update={"sources": free})


def sample(papers: Sequence[Paper], brief: ResearchBrief, count: int, seed: int) -> list[Paper]:
    """``count`` random papers the model would have to judge; the same ones for the same seed."""
    usable = [p for p in deduplicate(papers) if p.abstract and prefilter(p, brief) is None]
    usable.sort(key=lambda paper: paper.key)
    return random.Random(seed).sample(usable, min(count, len(usable)))  # noqa: S311


async def collect(
    brief: ResearchBrief, pool: SourcePool, queries: Sequence[str], *, count: int, seed: int
) -> tuple[list[Paper], tuple[str, ...]]:
    """The sampled papers, and notes on sources that failed or found nothing."""
    results = await run_searches(
        pool, [build_query(brief), *queries], since=brief.since, max_results=count
    )
    return sample(results.papers, brief, count, seed), results.notes


async def _run(args: argparse.Namespace) -> None:
    brief = load_brief(args.brief)
    check_new(args.out)  # before searching, not only when saving
    async with McpSourcePool(free_sources(args.sources), kinds=SEARCH) as pool:
        papers, notes = await collect(brief, pool, args.query, count=args.count, seed=args.seed)
    save_unlabelled(args.out, brief, papers)
    for note in notes:
        print(note)
    print(f"{len(papers)} papers to label in {args.out / PAPERS_FILE}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect papers to label for a screening eval.")
    parser.add_argument("--brief", type=Path, default=Path("config/brief.yaml"))
    parser.add_argument("--out", type=Path, required=True, help="new golden set folder")
    parser.add_argument("--query", action="append", default=[], help="extra query (repeatable)")
    parser.add_argument("--count", type=int, default=20)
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
