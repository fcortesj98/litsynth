"""LLM layer: per-agent model configuration, a provider-agnostic chat-model factory,
and token/cost tracking with a per-run cost cap.

See ``docs/adr/0005-llm-backends-and-model-config.md`` and
``docs/adr/0006-cost-tracking-and-budget-cap.md``.
"""

from litsynth.llm.config import ModelOverride, ModelsConfig, ModelSpec
from litsynth.llm.errors import translate_llm_errors
from litsynth.llm.factory import ModelPricing, ResolvedModel, build_chat_model
from litsynth.llm.prompts import build_messages
from litsynth.llm.usage import AgentUsage, UsageCallback, UsageReport, UsageTracker

__all__ = [
    "AgentUsage",
    "ModelOverride",
    "ModelPricing",
    "ModelSpec",
    "ModelsConfig",
    "ResolvedModel",
    "UsageCallback",
    "UsageReport",
    "UsageTracker",
    "build_chat_model",
    "build_messages",
    "translate_llm_errors",
]
