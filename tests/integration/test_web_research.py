"""`web_research` with real services. Run locally only: ``uv run pytest -m integration``.

- Query writing: one short call to the model in ``config/models.yaml``.
- Tavily: one search through the real ``litsynth-web`` server (1 of the free monthly searches),
  skipped without ``TAVILY_API_KEY``. Google web is not called: it costs a SerpApi search.
"""

from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest

from litsynth.agents.query_plan import MAX_GENERATED, plan_queries
from litsynth.agents.web_research import SYSTEM_PROMPT
from litsynth.core.models import ResearchBrief
from litsynth.core.settings import Settings
from litsynth.llm.config import ModelsConfig
from litsynth.llm.factory import build_chat_model
from litsynth.sources.base import WEB, SourceQuery
from litsynth.sources.config import SourcesConfig
from litsynth.sources.mcp import McpSourcePool, load_environment

pytestmark = pytest.mark.integration

CONFIG = Path(__file__).parents[2] / "config"
BRIEF = ResearchBrief(
    question="How is retrieval-augmented generation used for industrial maintenance?",
    subject="retrieval-augmented generation",
    domain="industrial maintenance",
    since=date(2023, 1, 1),
)


async def test_model_writes_web_queries(require_settings: Callable[..., Settings]) -> None:
    settings = require_settings(
        "llm_base_url",
        "llm_api_key",
        "llm_model",
        "llm_price_input_per_mtok",
        "llm_price_output_per_mtok",
    )
    spec = ModelsConfig.load(CONFIG / "models.yaml").spec_for("web_research")
    llm = build_chat_model(spec, settings).chat_model
    queries, notes = await plan_queries(llm, SYSTEM_PROMPT, BRIEF, agent="web_research")
    print(f"queries: {queries}")
    assert notes == ()
    assert 3 <= len(queries) <= 1 + MAX_GENERATED
    assert not any(word in q for q in queries for word in ('"', "site:", " AND "))


async def test_tavily_through_the_web_server() -> None:
    environ = load_environment()
    if not environ.get("TAVILY_API_KEY"):
        pytest.skip("needs TAVILY_API_KEY in .env")
    config = SourcesConfig.load(CONFIG / "sources.yaml")
    config = config.model_copy(update={"web": {"tavily": config.web["tavily"]}})
    async with McpSourcePool(config, kinds=WEB, environ=environ) as pool:
        query = SourceQuery(text="predictive maintenance LLM technical report", limit=5)
        papers = await pool.sources["tavily"].search(query)
    print([(paper.title, paper.url) for paper in papers])
    assert papers
    assert all(paper.url and paper.title for paper in papers)
