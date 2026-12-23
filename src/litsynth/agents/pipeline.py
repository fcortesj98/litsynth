"""Pipeline configuration: which agent runs each stage, and the screening settings.

``config/pipeline.yaml`` maps every stage in `litsynth.agents.stages.STAGES` to a registered
agent; optional stages may be left out. `check_pipeline` verifies that each agent uses its
stage's contract before anything runs. See ``docs/adr/0007-pipeline-stages.md``.
"""

from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from litsynth.agents.base import Agent
from litsynth.agents.registry import AgentRegistry
from litsynth.agents.stages import STAGES, Stage, StageName
from litsynth.core.errors import AgentRegistrationError, PipelineConfigError

#: Stages that may list several agents; their outputs are merged (see `SearchGroup`).
MULTI_AGENT_STAGES: frozenset[StageName] = frozenset({"search"})


class ScreeningSettings(BaseModel):
    """Batching and limits for the two screening passes (``docs/screening-method.md``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    abstract_batch_size: int = Field(default=20, ge=1, le=200)
    full_batch_size: int = Field(default=3, ge=1, le=50)
    concurrent_batches: int = Field(
        default=5, ge=1, le=20, description="Most batches screened at the same time."
    )
    max_full_text: int = Field(
        default=30, ge=0, description="Most papers whose full text is retrieved and re-screened."
    )
    title_rule: bool = Field(
        default=True, description="Let the pre-filter reject errata and editorials by title."
    )
    extra_generic_subjects: tuple[str, ...] = Field(
        default=(), description="Words to drop from subjects, on top of the built-in list."
    )


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stages: dict[StageName, str | tuple[str, ...]] = Field(
        description="Agent per stage; `search` may list several, run together and merged."
    )
    screening: ScreeningSettings = ScreeningSettings()

    @model_validator(mode="after")
    def _every_stage_has_an_agent(self) -> Self:
        missing = [s.name for s in STAGES if not s.optional and s.name not in self.stages]
        if missing:
            raise ValueError(f"no agent configured for stages: {', '.join(missing)}")
        for stage, names in self.stages.items():
            if isinstance(names, str):
                continue
            if stage not in MULTI_AGENT_STAGES:
                raise ValueError(f"stage {stage!r} takes one agent, not a list")
            if not names or len(set(names)) != len(names):
                raise ValueError(f"stage {stage!r} needs a non-empty list of distinct agents")
        return self

    def agent_names(self, stage: StageName) -> tuple[str, ...]:
        """The agents configured for ``stage``, in order; none for an optional stage left out."""
        names = self.stages.get(stage, ())
        return (names,) if isinstance(names, str) else names

    @classmethod
    def load(cls, path: Path) -> Self:
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            return cls.model_validate(raw)
        except (OSError, yaml.YAMLError, ValidationError) as error:
            raise PipelineConfigError(f"invalid pipeline config {path}: {error}") from error


def check_pipeline(
    config: PipelineConfig, registry: AgentRegistry
) -> dict[StageName, tuple[type[Agent], ...]]:
    """Resolve each stage's agent classes, checking each is enabled and fits the stage contract."""
    resolved: dict[StageName, tuple[type[Agent], ...]] = {}
    for stage in STAGES:
        if stage.name not in config.stages:  # optional, and left out
            continue
        resolved[stage.name] = tuple(
            _resolve(stage, name, registry) for name in config.agent_names(stage.name)
        )
    return resolved


def _resolve(stage: Stage, name: str, registry: AgentRegistry) -> type[Agent]:
    try:
        agent_cls = registry.get(name)
    except AgentRegistrationError as error:
        raise PipelineConfigError(f"stage {stage.name!r}: {error}") from error
    if agent_cls.input_model is not stage.input_model or not issubclass(
        agent_cls.output_model, stage.output_model
    ):
        raise PipelineConfigError(
            f"agent {name!r} cannot serve stage {stage.name!r}: it takes "
            f"{agent_cls.input_model.__name__} and returns {agent_cls.output_model.__name__}, "
            f"the stage needs {stage.input_model.__name__} -> {stage.output_model.__name__}"
        )
    return agent_cls
