"""Build LangChain chat models from a `ModelSpec` and the settings.

Two backends, switchable by configuration alone:

- ``openai_compatible``: any OpenAI-compatible endpoint (``LLM_BASE_URL``, ``LLM_API_KEY``,
  ``LLM_MODEL``). Its per-token prices (``LLM_PRICE_*``) are required, so the per-run cost cap
  can always be enforced.
- ``ollama``: local open-weight models served by Ollama (``OLLAMA_BASE_URL``), priced at zero.
"""

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field

from litsynth.core.errors import LLMConfigError
from litsynth.core.settings import Settings
from litsynth.llm.config import ModelSpec

_PER_MILLION = Decimal(1_000_000)


class ModelPricing(BaseModel):
    """USD per one million tokens."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_per_mtok: Decimal = Field(ge=0)
    output_per_mtok: Decimal = Field(ge=0)

    def cost(self, input_tokens: int, output_tokens: int) -> Decimal:
        return (
            Decimal(input_tokens) * self.input_per_mtok
            + Decimal(output_tokens) * self.output_per_mtok
        ) / _PER_MILLION


FREE = ModelPricing(input_per_mtok=Decimal(0), output_per_mtok=Decimal(0))


@dataclass(frozen=True, slots=True)
class ResolvedModel:
    """A ready chat model plus what the usage tracker needs to price its calls."""

    chat_model: BaseChatModel
    spec: ModelSpec
    model_name: str
    pricing: ModelPricing


def build_chat_model(spec: ModelSpec, settings: Settings) -> ResolvedModel:
    """Build the chat model described by ``spec``; raise `LLMConfigError` if incomplete."""
    if spec.backend == "ollama":
        return _build_ollama(spec, settings)
    return _build_openai_compatible(spec, settings)


def _common_kwargs(spec: ModelSpec) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if spec.temperature is not None:
        kwargs["temperature"] = spec.temperature
    if spec.max_tokens is not None:
        kwargs["max_tokens"] = spec.max_tokens
    return kwargs


def _build_openai_compatible(spec: ModelSpec, settings: Settings) -> ResolvedModel:
    model = spec.model or settings.llm_model
    missing = [
        name
        for name, value in (
            ("LLM_BASE_URL", settings.llm_base_url),
            ("LLM_API_KEY", settings.llm_api_key),
            ("LLM_MODEL", model),
            ("LLM_PRICE_INPUT_PER_MTOK", settings.llm_price_input_per_mtok),
            ("LLM_PRICE_OUTPUT_PER_MTOK", settings.llm_price_output_per_mtok),
        )
        if value is None
    ]
    if missing:
        raise LLMConfigError(
            "the OpenAI-compatible backend needs these settings in .env or the environment: "
            + ", ".join(missing)
        )
    assert settings.llm_api_key is not None  # noqa: S101 - narrowed by the check above
    assert settings.llm_price_input_per_mtok is not None  # noqa: S101
    assert settings.llm_price_output_per_mtok is not None  # noqa: S101
    assert model is not None  # noqa: S101
    chat_model = init_chat_model(
        model,
        model_provider="openai",
        base_url=str(settings.llm_base_url),
        api_key=settings.llm_api_key.get_secret_value(),
        timeout=spec.timeout,
        max_retries=spec.max_retries,
        **_common_kwargs(spec),
    )
    pricing = ModelPricing(
        input_per_mtok=settings.llm_price_input_per_mtok,
        output_per_mtok=settings.llm_price_output_per_mtok,
    )
    return ResolvedModel(chat_model, spec, model, pricing)


def _build_ollama(spec: ModelSpec, settings: Settings) -> ResolvedModel:
    if spec.model is None:
        raise LLMConfigError("the ollama backend needs `model` set in config/models.yaml")
    chat_model = init_chat_model(
        spec.model,
        model_provider="ollama",
        base_url=str(settings.ollama_base_url).rstrip("/"),
        client_kwargs={"timeout": spec.timeout},
        **_common_kwargs(spec),
    )
    return ResolvedModel(chat_model, spec, spec.model, FREE)
