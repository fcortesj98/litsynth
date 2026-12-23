"""`abstract_lookup` against the real server in ``config/sources.yaml``. Run locally only:
``uv run pytest -m integration``. Skipped when ``uvx`` is not installed or OpenAlex refuses.
"""

import shutil
from pathlib import Path

import pytest

from litsynth.agents.abstract_lookup import AbstractLookup
from litsynth.agents.base import AgentDeps
from litsynth.agents.stages import EnrichInput
from litsynth.core.models import Paper, PaperIds
from litsynth.core.settings import Settings
from litsynth.graph.runner import mcp_sources

pytestmark = pytest.mark.integration

CONFIG = Path(__file__).parents[2] / "config" / "sources.yaml"
PAPER = Paper(
    ids=PaperIds(doi="10.1371/journal.pcbi.1004668"),
    title="A Quick Introduction to Version Control with Git and GitHub",
)


@pytest.mark.skipif(shutil.which("uvx") is None, reason="needs uvx to start the MCP server")
async def test_lookup_answers(tmp_path: Path) -> None:
    agent = AbstractLookup(AgentDeps(settings=Settings(), sources=mcp_sources(CONFIG, tmp_path)))
    output = await agent(EnrichInput(papers=(PAPER,)))
    print(f"found: {list(output.abstracts)}; notes: {output.notes}")
    if output.notes:
        pytest.skip(f"lookup unavailable: {output.notes}")
    assert set(output.abstracts) <= {PAPER.key}
