"""The publisher TDM routes through the real ``litsynth-tdm`` server. Run locally only:
``uv run pytest -m integration``.

Each publisher test runs only when its key is set in ``.env``. Only open-access articles are
used; for Wiley and Elsevier a clear refusal also passes, since entitlement depends on the
key and network. Override the DOIs with ``LITSYNTH_TEST_<PUBLISHER>_DOI``.
"""

import os
from pathlib import Path

import pytest
import yaml
from dotenv import dotenv_values

from litsynth.core.errors import SourceError
from litsynth.core.models import PaperIds
from litsynth.graph.runner import mcp_sources
from litsynth.sources.base import FULLTEXT
from litsynth.sources.config import SourcesConfig
from litsynth.sources.mcp import McpSourcePool

pytestmark = pytest.mark.integration

ROOT = Path(__file__).parents[2]
CONFIG = ROOT / "config" / "sources.yaml"
ENV = {**{k: v for k, v in dotenv_values(ROOT / ".env").items() if v}, **os.environ}
#: (key, open-access DOI, whether full text is required)
PUBLISHERS = {
    "springer": ("SPRINGER_NATURE_API_KEY", "10.1186/s13059-014-0550-8", True),
    "elsevier": ("ELSEVIER_API_KEY", "10.1016/j.cell.2020.02.052", False),
    "wiley": ("WILEY_TDM_TOKEN", "10.1002/pst.433", False),
}
REFUSALS = ("access refused", "not entitled", "HTTP 404")


async def test_server_starts_and_reports_a_missing_key(tmp_path: Path) -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    server = {**config["servers"]["springer_tdm"], "enabled_if_env": []}
    route = config["fulltext"]["springer_tdm"]
    path = tmp_path / "sources.yaml"
    path.write_text(
        yaml.safe_dump({"servers": {"springer_tdm": server}, "fulltext": {"springer_tdm": route}})
    )
    async with McpSourcePool(SourcesConfig.load(path), kinds=FULLTEXT, environ={}) as pool:
        with pytest.raises(SourceError, match="SPRINGER_NATURE_API_KEY is not set"):
            await pool.routes["springer_tdm"].fetch(PaperIds(doi="10.1007/x"))


@pytest.mark.parametrize("publisher", sorted(PUBLISHERS))
async def test_publisher_route(publisher: str, tmp_path: Path) -> None:
    key, doi, required = PUBLISHERS[publisher]
    if not ENV.get(key):
        pytest.skip(f"set {key} in .env to test the {publisher} route")
    doi = ENV.get(f"LITSYNTH_TEST_{publisher.upper()}_DOI", doi)
    async with mcp_sources(CONFIG, tmp_path)(FULLTEXT) as pool:
        route = pool.routes[f"{publisher}_tdm"]
        try:
            text, problem = (await route.fetch(PaperIds(doi=doi))).text, ""
        except SourceError as error:
            text, problem = "", error.detail
    print(f"{publisher} {doi}: {problem or f'{len(text)} characters'}")
    if problem:
        assert not required, problem
        assert any(reason in problem for reason in REFUSALS), problem
    else:
        assert len(text) >= 5000
