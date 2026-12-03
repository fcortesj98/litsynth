"""Per-agent model configuration, loaded from ``config/models.yaml``.

The file holds a ``default`` model spec and optional per-agent overrides. Endpoint, key, model
name and prices for the OpenAI-compatible backend come from settings (``.env``), never from
this file, so it stays free of environment-specific values.
"""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from litsynth.core.errors import LLMConfigError

Backend = Literal["openai_compatible", "ollama"]


class ModelSpec(BaseModel):
    """How to build the chat model for one agent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: Backend = "openai_compatible"
    #: Model name. For ``openai_compatible`` it defaults to the ``LLM_MODEL`` setting.
    model: str | None = None
    #: Sent only when set. Unset means the model's own default; some reasoning models reject
    #: any temperature other than their default.
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, gt=0)
    timeout: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=2, ge=0)


class ModelOverride(BaseModel):
    """Per-agent changes to the default spec. Unset fields inherit from ``default``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: Backend | None = None
    model: str | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, gt=0)
    timeout: float | None = Field(default=None, gt=0)
    max_retries: int | None = Field(default=None, ge=0)


class ModelsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    default: ModelSpec = ModelSpec()
    agents: dict[str, ModelOverride] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Self:
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            return cls.model_validate(raw)
        except (OSError, yaml.YAMLError, ValidationError) as error:
            raise LLMConfigError(f"invalid models config {path}: {error}") from error

    def spec_for(self, agent_name: str) -> ModelSpec:
        """The default spec with this agent's override (if any) applied."""
        override = self.agents.get(agent_name)
        if override is None:
            return self.default
        changes = override.model_dump(exclude_none=True)
        if changes.get("backend", self.default.backend) != self.default.backend:
            # A different backend must not inherit the default backend's model name.
            changes.setdefault("model", None)
        return ModelSpec.model_validate({**self.default.model_dump(), **changes})
