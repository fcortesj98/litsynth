"""Plug-in registry for agents.

Agents are discovered from the ``litsynth.agents`` entry point group, so a package (built-in or
third-party) adds an agent by declaring, in its ``pyproject.toml``::

    [project.entry-points."litsynth.agents"]
    screening = "litsynth.agents.screening:ScreeningAgent"

Which discovered agents are active is configuration (``config/agents.yaml``), not code.
"""

import inspect
import re
from collections.abc import Iterable
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from litsynth.agents.base import Agent, AgentDeps
from litsynth.core.errors import AgentDependencyError, AgentRegistrationError

ENTRY_POINT_GROUP = "litsynth.agents"
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


class AgentsConfig(BaseModel):
    """Which agents are active. ``enabled=None`` means every discovered agent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: tuple[str, ...] | None = None
    disabled: tuple[str, ...] = ()

    @classmethod
    def load(cls, path: Path) -> Self:
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            return cls.model_validate(raw)
        except (OSError, yaml.YAMLError, ValidationError) as error:
            raise AgentRegistrationError(f"invalid agents config {path}: {error}") from error


def validate_agent_class(agent_cls: Any) -> None:
    """Raise `AgentRegistrationError` unless ``agent_cls`` satisfies the agent contract."""
    label = getattr(agent_cls, "__qualname__", repr(agent_cls))

    def fail(reason: str) -> AgentRegistrationError:
        return AgentRegistrationError(f"invalid agent {label}: {reason}")

    if not inspect.isclass(agent_cls):
        raise fail("not a class")
    if inspect.isabstract(agent_cls):
        raise fail("abstract methods are not implemented")
    name = getattr(agent_cls, "name", None)
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise fail("`name` must be a snake_case string")
    description = getattr(agent_cls, "description", None)
    if not isinstance(description, str) or not description.strip():
        raise fail("`description` must be a non-empty string")
    for attr in ("input_model", "output_model"):
        model = getattr(agent_cls, attr, None)
        if not (inspect.isclass(model) and issubclass(model, BaseModel)):
            raise fail(f"`{attr}` must be a Pydantic model class")
    if not isinstance(getattr(agent_cls, "needs_llm", None), bool):
        raise fail("`needs_llm` must be a bool")
    # Without its own __call__, this resolves to type.__call__, which is not a coroutine.
    if not inspect.iscoroutinefunction(agent_cls.__call__):
        raise fail("`__call__` must be an async method")


class AgentRegistry:
    """Maps agent names to agent classes."""

    def __init__(self) -> None:
        self._agents: dict[str, type[Agent]] = {}

    def register[T](self, agent_cls: type[T]) -> type[T]:
        """Register an agent class (usable as a decorator); re-registering it is a no-op."""
        validate_agent_class(agent_cls)
        name: str = agent_cls.name  # type: ignore[attr-defined]  # checked by validate_agent_class
        existing = self._agents.get(name)
        if existing is not None and existing is not agent_cls:
            raise AgentRegistrationError(
                f"agent name {name!r} is already used by {existing.__qualname__}"
            )
        self._agents[name] = agent_cls  # type: ignore[assignment]  # validated above
        return agent_cls

    def discover(self, eps: Iterable[EntryPoint] | None = None) -> list[str]:
        """Register agents from the ``litsynth.agents`` entry points; return their names."""
        found: list[str] = []
        for ep in entry_points(group=ENTRY_POINT_GROUP) if eps is None else eps:
            try:
                agent_cls = ep.load()
            except Exception as error:
                raise AgentRegistrationError(
                    f"cannot load agent entry point {ep.name!r} ({ep.value}): {error}"
                ) from error
            self.register(agent_cls)
            found.append(agent_cls.name)
        return found

    def apply_config(self, config: AgentsConfig) -> None:
        """Keep only the agents the config enables. Unknown names are errors (likely typos)."""
        for listed in (config.enabled or ()), config.disabled:
            unknown = sorted(set(listed) - self._agents.keys())
            if unknown:
                raise AgentRegistrationError(
                    f"agents config names unknown agents {unknown}; known: {self.names()}"
                )
        keep = set(config.enabled) if config.enabled is not None else set(self._agents)
        keep -= set(config.disabled)
        self._agents = {name: cls for name, cls in self._agents.items() if name in keep}

    @classmethod
    def from_config(cls, path: Path | None = None) -> Self:
        """Discover agents from entry points, then apply ``path`` (if given)."""
        registry = cls()
        registry.discover()
        if path is not None:
            registry.apply_config(AgentsConfig.load(path))
        return registry

    def names(self) -> list[str]:
        return sorted(self._agents)

    def get(self, name: str) -> type[Agent]:
        try:
            return self._agents[name]
        except KeyError:
            raise AgentRegistrationError(
                f"unknown agent {name!r}; registered: {self.names()}"
            ) from None

    def build(self, name: str, deps: AgentDeps) -> Agent:
        """Instantiate a registered agent with its dependencies."""
        agent_cls = self.get(name)
        if agent_cls.needs_llm and deps.llm is None:
            raise AgentDependencyError(f"agent {name!r} needs an LLM; configure a model for it")
        return agent_cls(deps)
