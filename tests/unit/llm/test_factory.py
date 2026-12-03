from decimal import Decimal
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from litsynth.core.errors import LLMConfigError
from litsynth.core.settings import Settings
from litsynth.llm.config import ModelSpec
from litsynth.llm.factory import FREE, ModelPricing, build_chat_model

HOSTED: dict[str, Any] = {
    "llm_base_url": "https://llm.example.test/v1",
    "llm_api_key": "sk-test",
    "llm_model": "test-model",
    "llm_price_input_per_mtok": "0.25",
    "llm_price_output_per_mtok": "1.5",
}


def settings(**values: Any) -> Settings:
    return Settings(_env_file=None, **values)


def test_openai_compatible_backend() -> None:
    resolved = build_chat_model(ModelSpec(max_tokens=100, timeout=5), settings(**HOSTED))
    model = resolved.chat_model
    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "test-model"
    assert model.openai_api_base == "https://llm.example.test/v1"
    assert model.max_tokens == 100
    assert resolved.model_name == "test-model"
    assert resolved.pricing == ModelPricing(
        input_per_mtok=Decimal("0.25"), output_per_mtok=Decimal("1.5")
    )


def _request_payload(model: ChatOpenAI) -> dict[str, Any]:
    return model._get_request_payload([HumanMessage(content="hi")])


def test_temperature_is_not_sent_unless_configured() -> None:
    # Reasoning models reject any non-default temperature, so the default sends none.
    unset = build_chat_model(ModelSpec(), settings(**HOSTED)).chat_model
    assert isinstance(unset, ChatOpenAI)
    assert "temperature" not in _request_payload(unset)

    zero = build_chat_model(ModelSpec(temperature=0), settings(**HOSTED)).chat_model
    assert isinstance(zero, ChatOpenAI)
    assert _request_payload(zero)["temperature"] == 0


def test_spec_model_overrides_llm_model_setting() -> None:
    resolved = build_chat_model(ModelSpec(model="other-model"), settings(**HOSTED))
    assert resolved.model_name == "other-model"


@pytest.mark.parametrize(
    ("field", "env_name"),
    [
        ("llm_base_url", "LLM_BASE_URL"),
        ("llm_api_key", "LLM_API_KEY"),
        ("llm_model", "LLM_MODEL"),
        ("llm_price_input_per_mtok", "LLM_PRICE_INPUT_PER_MTOK"),
        ("llm_price_output_per_mtok", "LLM_PRICE_OUTPUT_PER_MTOK"),
    ],
)
def test_openai_compatible_requires_every_setting(field: str, env_name: str) -> None:
    values = {k: v for k, v in HOSTED.items() if k != field}
    with pytest.raises(LLMConfigError, match=env_name):
        build_chat_model(ModelSpec(), settings(**values))


def test_missing_settings_are_listed_together() -> None:
    with pytest.raises(LLMConfigError, match="LLM_BASE_URL, LLM_API_KEY, LLM_MODEL"):
        build_chat_model(ModelSpec(), settings())


def test_ollama_backend() -> None:
    resolved = build_chat_model(
        ModelSpec(backend="ollama", model="qwen3:8b", temperature=0.1),
        settings(ollama_base_url="http://ollama.example.test:11434"),
    )
    model = resolved.chat_model
    assert isinstance(model, ChatOllama)
    assert model.model == "qwen3:8b"
    assert model.base_url == "http://ollama.example.test:11434"
    assert model.temperature == pytest.approx(0.1)
    assert resolved.pricing == FREE


def test_ollama_needs_no_hosted_settings_but_a_model() -> None:
    with pytest.raises(LLMConfigError, match="ollama backend needs `model`"):
        build_chat_model(ModelSpec(backend="ollama"), settings())


def test_pricing_cost() -> None:
    pricing = ModelPricing(input_per_mtok=Decimal("0.10"), output_per_mtok=Decimal("0.50"))
    assert pricing.cost(1_000_000, 0) == Decimal("0.10")
    assert pricing.cost(2_000, 1_000) == Decimal("0.0007")
    assert FREE.cost(10**9, 10**9) == 0
