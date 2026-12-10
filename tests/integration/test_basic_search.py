"""`basic_search` against the real MCP servers in ``config/sources.yaml``. Run locally only:
``uv run pytest -m integration``. Skipped when ``uvx`` is not installed.

Uses one SerpApi search when ``SERPAPI_API_KEY`` is set.
"""

import shutil
from datetime import date
from pathlib import Path

import pytest

from litsynth.agents.base import AgentDeps
from litsynth.agents.basic_search import BasicSearch
from litsynth.agents.stages import SearchInput
from litsynth.core.models import ResearchBrief
from litsynth.core.settings import Settings
from litsynth.graph.runner import mcp_sources

pytestmark = pytest.mark.integration

CONFIG = Path(__file__).parents[2] / "config" / "sources.yaml"


@pytest.mark.skipif(shutil.which("uvx") is None, reason="needs uvx to start the MCP servers")
async def test_basic_search_finds_papers(tmp_path: Path) -> None:
    agent = BasicSearch(AgentDeps(settings=Settings(), sources=mcp_sources(CONFIG, tmp_path)))
    brief = ResearchBrief(
        question="How is retrieval-augmented generation used in industrial maintenance?",
        subject="retrieval augmented generation",
        domain="industrial maintenance",
        since=date(2023, 1, 1),
    )
    output = await agent(SearchInput(brief=brief, max_results=2))
    print(f"{len(output.papers)} papers; notes: {output.notes}")
    assert output.papers
    assert all(p.title and p.sources for p in output.papers)
