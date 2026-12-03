"""Live checks of the LLM backends. Run locally only: ``uv run pytest -m integration``.

Each test sends one tiny prompt and is skipped when its backend is not configured.
"""

import os
from collections.abc import Callable

import httpx
import pytest

from litsynth.core.settings import Settings
from litsynth.llm.config import ModelSpec
from litsynth.llm.factory import build_chat_model

pytestmark = pytest.mark.integration

PROMPT = "Reply with the single word: OK"


def test_openai_compatible_endpoint(require_settings: Callable[..., Settings]) -> None:
    settings = require_settings(
        "llm_base_url",
        "llm_api_key",
        "llm_model",
        "llm_price_input_per_mtok",
        "llm_price_output_per_mtok",
    )
    resolved = build_chat_model(ModelSpec(max_retries=0, timeout=60), settings)
    reply = resolved.chat_model.invoke(PROMPT)

    assert str(reply.content).strip()
    usage = reply.usage_metadata
    assert usage is not None
    assert usage["input_tokens"] > 0
    assert resolved.pricing.cost(usage["input_tokens"], usage["output_tokens"]) >= 0


def test_ollama() -> None:
    model = os.environ.get("LITSYNTH_TEST_OLLAMA_MODEL")
    if not model:
        pytest.skip("set LITSYNTH_TEST_OLLAMA_MODEL to a pulled model, e.g. qwen3:0.6b")
    settings = Settings()
    base_url = str(settings.ollama_base_url).rstrip("/")
    try:
        httpx.get(f"{base_url}/api/tags", timeout=2, trust_env=False).raise_for_status()
    except httpx.HTTPError:
        pytest.skip(f"no Ollama server at {base_url}")

    resolved = build_chat_model(ModelSpec(backend="ollama", model=model, timeout=120), settings)
    reply = resolved.chat_model.invoke(PROMPT)

    assert str(reply.content).strip()
    assert resolved.pricing.cost(1000, 1000) == 0
