"""LLM layer: per-agent model configuration and a provider-agnostic chat-model factory.

See ``docs/adr/0005-llm-backends-and-model-config.md``.
"""

from litsynth.llm.config import ModelOverride, ModelsConfig, ModelSpec
from litsynth.llm.errors import translate_llm_errors
from litsynth.llm.factory import ModelPricing, ResolvedModel, build_chat_model

__all__ = [
    "ModelOverride",
    "ModelPricing",
    "ModelSpec",
    "ModelsConfig",
    "ResolvedModel",
    "build_chat_model",
    "translate_llm_errors",
]
