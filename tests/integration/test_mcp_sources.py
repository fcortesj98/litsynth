"""Live search through the MCP servers in ``config/sources.yaml``. Run locally only:
``uv run pytest -m integration``. Skipped when ``uvx`` is not installed.

Free public APIs rate-limit shared IP addresses, so one source failing is reported, not fatal;
the test fails only if no source returns a paper.
"""

import shutil
from datetime import date
from pathlib import Path

import pytest

from litsynth.core.errors import SourceError
from litsynth.sources import McpSourcePool, SourceQuery, SourcesConfig

pytestmark = pytest.mark.integration

CONFIG = Path(__file__).parents[2] / "config" / "sources.yaml"


@pytest.mark.skipif(shutil.which("uvx") is None, reason="needs uvx to start the MCP servers")
async def test_each_enabled_source_answers() -> None:
    query = SourceQuery(text="retrieval augmented generation", since=date(2023, 1, 1), limit=2)
    found: dict[str, int] = {}
    failed: dict[str, str] = {}
    async with McpSourcePool(SourcesConfig.load(CONFIG)) as pool:
        for name, source in pool.sources.items():
            try:
                papers = await source.search(query)
            except SourceError as error:
                failed[name] = error.detail
                continue
            found[name] = len(papers)
            assert all(p.title and name in p.sources for p in papers)
    print(f"papers per source: {found}; failed: {failed}")
    assert any(found.values()), f"no source returned a paper: {failed}"
