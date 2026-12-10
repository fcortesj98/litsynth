"""`mcp_retrieve` against the real MCP servers in ``config/sources.yaml``. Run locally only:
``uv run pytest -m integration``. Skipped when ``uvx`` is not installed.

Uses open-access papers only: a CC-BY article in PubMed Central and an arXiv preprint.
"""

import shutil
from pathlib import Path

import pytest

from litsynth.agents.base import AgentDeps
from litsynth.agents.mcp_retrieve import McpRetrieve
from litsynth.agents.stages import RetrieveInput
from litsynth.core.models import Paper, PaperIds
from litsynth.core.settings import Settings
from litsynth.graph.runner import mcp_sources

pytestmark = pytest.mark.integration

CONFIG = Path(__file__).parents[2] / "config" / "sources.yaml"
PAPERS = (
    Paper(
        ids=PaperIds(doi="10.1371/journal.pcbi.1004668", pmid="26785377"),
        title="A Quick Introduction to Version Control with Git and GitHub",
    ),
    Paper(ids=PaperIds(arxiv="2501.00309"), title="Retrieval-Augmented Generation with Graphs"),
)


@pytest.mark.skipif(shutil.which("uvx") is None, reason="needs uvx to start the MCP servers")
async def test_mcp_retrieve_gets_open_access_full_text(tmp_path: Path) -> None:
    agent = McpRetrieve(AgentDeps(settings=Settings(), sources=mcp_sources(CONFIG, tmp_path)))
    output = await agent(RetrieveInput(papers=PAPERS))
    routes = {d.paper_key: (d.status, d.route, len(d.text or "")) for d in output.documents}
    print(f"documents: {routes}; notes: {output.notes}")
    assert routes["doi:10.1371/journal.pcbi.1004668"][:2] == ("full_text", "pmc_by_pmid")
    assert routes["arxiv:2501.00309"][:2] == ("full_text", "arxiv")
