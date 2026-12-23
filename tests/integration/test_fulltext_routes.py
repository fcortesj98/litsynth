"""Full-text routes through the real MCP servers in ``config/sources.yaml``. Run locally only:
``uv run pytest -m integration``. Skipped when ``uvx`` is not installed.

Uses open-access papers only: a CC-BY article in PubMed Central and an arXiv preprint.
"""

import shutil
from pathlib import Path

import pytest

from litsynth.core.models import PaperIds
from litsynth.sources import McpSourcePool, SourcesConfig
from litsynth.sources.base import FULLTEXT

pytestmark = pytest.mark.integration

CONFIG = Path(__file__).parents[2] / "config" / "sources.yaml"
CASES = {
    "pmc_by_pmcid": PaperIds(pmcid="PMC4718703"),
    "pmc_by_pmid": PaperIds(pmid="26785377"),
    "arxiv": PaperIds(arxiv="2501.00309"),
}


@pytest.mark.skipif(shutil.which("uvx") is None, reason="needs uvx to start the MCP servers")
async def test_open_access_routes_return_full_text(tmp_path: Path) -> None:
    pool = McpSourcePool(SourcesConfig.load(CONFIG), kinds=FULLTEXT, save_path=tmp_path)
    async with pool:
        lengths = {}
        for name, ids in CASES.items():
            route = pool.routes[name]
            assert route.accepts(ids)
            lengths[name] = len((await route.fetch(ids)).text)
    print(f"characters per route: {lengths}")
    assert all(length > 10_000 for length in lengths.values())
