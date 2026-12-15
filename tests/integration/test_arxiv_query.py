"""The arXiv source with a multi-word query. Run locally only: ``uv run pytest -m integration``.

One free arXiv call. Before ``{text_terms}``, the server searched such queries as one exact
phrase and found nothing.
"""

import shutil
from pathlib import Path

import pytest

from litsynth.sources.base import SEARCH, SourceQuery
from litsynth.sources.config import SourcesConfig
from litsynth.sources.mcp import McpSourcePool

pytestmark = pytest.mark.integration

CONFIG = Path(__file__).parents[2] / "config" / "sources.yaml"


@pytest.mark.skipif(shutil.which("uvx") is None, reason="needs uvx to start the MCP server")
async def test_arxiv_finds_papers_for_a_multi_word_query() -> None:
    config = SourcesConfig.load(CONFIG)
    config = config.model_copy(update={"sources": {"arxiv": config.sources["arxiv"]}})
    async with McpSourcePool(config, kinds=SEARCH) as pool:
        query = SourceQuery(
            text="retrieval-augmented generation for industrial maintenance", limit=5
        )
        papers = await pool.sources["arxiv"].search(query)
    print([paper.title for paper in papers])
    assert papers
    assert all(paper.ids.arxiv for paper in papers)
