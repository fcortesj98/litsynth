"""Screening quality on every golden set, with the real model in ``config/models.yaml``.

Run manually: ``uv run pytest tests/evals/test_screening.py -m eval -s``. One model call per
20 papers. Private sets live in ``data/golden/``; published ones in ``tests/evals/screening/``.
"""

from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

import pytest

from litsynth.agents.base import AgentDeps
from litsynth.agents.llm_screen import LlmScreen
from litsynth.agents.pipeline import PipelineConfig
from litsynth.core.settings import Settings
from litsynth.evals.golden import PAPERS_FILE, load_golden_set
from litsynth.evals.screening import report, screen_abstracts
from litsynth.llm.config import ModelsConfig
from litsynth.llm.factory import build_chat_model
from litsynth.llm.usage import UsageTracker

pytestmark = pytest.mark.eval

ROOT = Path(__file__).parents[2]
SETS = [
    path.parent
    for base in (ROOT / "tests" / "evals" / "screening", ROOT / "data" / "golden")
    for path in sorted(base.glob(f"*/{PAPERS_FILE}"))
]


@pytest.mark.skipif(not SETS, reason="no golden set; see tests/evals/README.md")
@pytest.mark.parametrize("folder", SETS, ids=lambda path: path.name)
async def test_screening_quality(folder: Path, require_settings: Callable[..., Settings]) -> None:
    golden = load_golden_set(folder)
    assert golden.labels  # fails before any model call if a label is missing
    settings = require_settings(
        "llm_base_url",
        "llm_api_key",
        "llm_model",
        "llm_price_input_per_mtok",
        "llm_price_output_per_mtok",
    )
    model = build_chat_model(
        ModelsConfig.load(ROOT / "config" / "models.yaml").spec_for("llm_screen"), settings
    )
    tracker = UsageTracker(cap_usd=Decimal("0.10"))
    handler = tracker.handler("llm_screen", model.pricing)
    agent = LlmScreen(AgentDeps(settings=settings, llm=model.chat_model, callbacks=(handler,)))
    screening = PipelineConfig.load(ROOT / "config" / "pipeline.yaml").screening
    decisions = await screen_abstracts(golden, agent, screening)
    print(f"\n{report(golden, decisions)}\nCost: ${tracker.summary().total.cost_usd:.4f}")
    assert set(decisions) == set(golden.labels)  # no pass mark yet: the numbers are a guide
