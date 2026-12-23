"""`llm_search`'s query writing with the real model in ``config/models.yaml``. Run locally only:
``uv run pytest -m integration``. One short model call; no source is searched.
"""

from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest

from litsynth.agents.llm_search import SYSTEM_PROMPT
from litsynth.agents.query_plan import MAX_GENERATED, plan_queries
from litsynth.core.models import ResearchBrief
from litsynth.core.settings import Settings
from litsynth.llm.config import ModelsConfig
from litsynth.llm.factory import build_chat_model

pytestmark = pytest.mark.integration

MODELS = Path(__file__).parents[2] / "config" / "models.yaml"
BRIEF = ResearchBrief(
    question="How is retrieval-augmented generation used for industrial maintenance?",
    subject="retrieval-augmented generation",
    domain="industrial maintenance",
    exclusion=("medical applications",),
    since=date(2023, 1, 1),
)


async def test_model_writes_usable_queries(require_settings: Callable[..., Settings]) -> None:
    settings = require_settings(
        "llm_base_url",
        "llm_api_key",
        "llm_model",
        "llm_price_input_per_mtok",
        "llm_price_output_per_mtok",
    )
    spec = ModelsConfig.load(MODELS).spec_for("llm_search")
    llm = build_chat_model(spec, settings).chat_model
    queries, notes = await plan_queries(llm, SYSTEM_PROMPT, BRIEF, agent="llm_search")
    print(f"queries: {queries}")
    assert notes == ()
    assert queries[0] == "retrieval-augmented generation industrial maintenance"
    assert 3 <= len(queries) <= 1 + MAX_GENERATED
    assert not any(word in q for q in queries for word in ('"', " AND ", " OR ", "("))
