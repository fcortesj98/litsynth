import types
from importlib.metadata import EntryPoint
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from litsynth.agents.base import AgentDeps, BaseAgent
from litsynth.agents.registry import (
    ENTRY_POINT_GROUP,
    AgentRegistry,
    AgentsConfig,
    validate_agent_class,
)
from litsynth.core.errors import AgentDependencyError, AgentRegistrationError
from litsynth.core.settings import Settings
from litsynth.testing.agents import EchoAgent, EchoInput, EchoOutput


class LlmAgent(BaseAgent[EchoInput, EchoOutput]):
    name = "needs_model"
    description = "Needs an LLM."
    needs_llm = True

    async def run(self, data: EchoInput) -> EchoOutput:
        return EchoOutput(text=str((await self.llm.ainvoke(data.text)).content))


def ep(name: str, target: str) -> EntryPoint:
    return EntryPoint(name=name, value=target, group=ENTRY_POINT_GROUP)


ECHO_EP = ep("echo", "litsynth.testing.agents:EchoAgent")


@pytest.fixture
def deps() -> AgentDeps:
    return AgentDeps(settings=Settings(_env_file=None))


# --- Validation -----------------------------------------------------------------------------


def _agent(**attrs: Any) -> type:
    async def run(self: Any, data: Any) -> Any:
        return data

    namespace = {"name": "ok", "description": "d", "run": run, **attrs}
    return types.new_class(
        "Custom", (BaseAgent[EchoInput, EchoOutput],), exec_body=lambda ns: ns.update(namespace)
    )


@pytest.mark.parametrize(
    ("candidate", "reason"),
    [
        ("not a class", "not a class"),
        (BaseAgent, "abstract"),
        (_agent(name="Bad-Name"), "snake_case"),
        (_agent(description="  "), "description"),
        (_agent(input_model=dict), "input_model"),
        (_agent(needs_llm="yes"), "needs_llm"),
        (type("Sync", (), {"name": "s", "description": "d", "needs_llm": False,
                           "input_model": EchoInput, "output_model": EchoOutput,
                           "__call__": lambda self, data: data}), "async"),
    ],
)  # fmt: skip
def test_invalid_agents_are_rejected(candidate: Any, reason: str) -> None:
    with pytest.raises(AgentRegistrationError, match=reason):
        validate_agent_class(candidate)


def test_valid_agent_passes() -> None:
    validate_agent_class(EchoAgent)


# --- Registration and lookup ----------------------------------------------------------------


def test_register_works_as_decorator_and_is_idempotent() -> None:
    registry = AgentRegistry()
    assert registry.register(EchoAgent) is EchoAgent
    registry.register(EchoAgent)
    assert registry.names() == ["echo"]
    assert registry.get("echo") is EchoAgent


def test_duplicate_name_is_rejected() -> None:
    registry = AgentRegistry()
    registry.register(EchoAgent)
    with pytest.raises(AgentRegistrationError, match="already used"):
        registry.register(_agent(name="echo"))


def test_unknown_agent_lists_known_ones() -> None:
    registry = AgentRegistry()
    registry.register(EchoAgent)
    with pytest.raises(AgentRegistrationError, match=r"unknown agent 'nope'.*\['echo'\]"):
        registry.get("nope")


async def test_build_injects_deps(deps: AgentDeps) -> None:
    registry = AgentRegistry()
    registry.register(EchoAgent)
    agent = registry.build("echo", deps)
    assert await agent({"text": "hi"}) == EchoOutput(text="hi")


async def test_build_requires_llm_when_needed(deps: AgentDeps) -> None:
    registry = AgentRegistry()
    registry.register(LlmAgent)
    with pytest.raises(AgentDependencyError, match="needs an LLM"):
        registry.build("needs_model", deps)
    llm = GenericFakeChatModel(messages=iter([AIMessage(content="from fake")]))
    agent = registry.build("needs_model", deps.model_copy(update={"llm": llm}))
    assert await agent({"text": "hi"}) == EchoOutput(text="from fake")


# --- Discovery and config -------------------------------------------------------------------


def test_discover_from_entry_points() -> None:
    registry = AgentRegistry()
    assert registry.discover([ECHO_EP]) == ["echo"]
    assert registry.get("echo") is EchoAgent


def test_discover_reports_broken_entry_points() -> None:
    with pytest.raises(AgentRegistrationError, match="cannot load agent entry point 'broken'"):
        AgentRegistry().discover([ep("broken", "litsynth.no_such_module:Agent")])


def test_discover_defaults_to_installed_entry_points(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_entry_points(*, group: str) -> list[EntryPoint]:
        calls.append(group)
        return [ECHO_EP]

    monkeypatch.setattr("litsynth.agents.registry.entry_points", fake_entry_points)
    registry = AgentRegistry.from_config()
    assert calls == [ENTRY_POINT_GROUP]
    assert registry.names() == ["echo"]


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (AgentsConfig(), ["echo", "needs_model"]),
        (AgentsConfig(enabled=("echo",)), ["echo"]),
        (AgentsConfig(disabled=("echo",)), ["needs_model"]),
        (AgentsConfig(enabled=("echo", "needs_model"), disabled=("needs_model",)), ["echo"]),
    ],
)
def test_apply_config(config: AgentsConfig, expected: list[str]) -> None:
    registry = AgentRegistry()
    registry.register(EchoAgent)
    registry.register(LlmAgent)
    registry.apply_config(config)
    assert registry.names() == expected


@pytest.mark.parametrize(
    "config", [AgentsConfig(enabled=("ecko",)), AgentsConfig(disabled=("ecko",))]
)
def test_config_naming_unknown_agent_is_an_error(config: AgentsConfig) -> None:
    registry = AgentRegistry()
    registry.register(EchoAgent)
    with pytest.raises(AgentRegistrationError, match=r"unknown agents \['ecko'\]"):
        registry.apply_config(config)


def test_from_config_reads_yaml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "litsynth.agents.registry.entry_points",
        lambda *, group: [ECHO_EP, ep("needs_model", f"{__name__}:LlmAgent")],
    )
    path = tmp_path / "agents.yaml"
    path.write_text("enabled: null\ndisabled: [needs_model]\n")
    assert AgentRegistry.from_config(path).names() == ["echo"]


def test_repository_agents_config_is_valid() -> None:
    config = AgentsConfig.load(Path(__file__).parents[3] / "config" / "agents.yaml")
    assert config == AgentsConfig()


@pytest.mark.parametrize("content", ["enabled: 3\n", "unknown_key: 1\n", "enabled: [\n"])
def test_invalid_agents_config_file(tmp_path: Path, content: str) -> None:
    path = tmp_path / "agents.yaml"
    path.write_text(content)
    with pytest.raises(AgentRegistrationError, match="invalid agents config"):
        AgentsConfig.load(path)


def test_missing_agents_config_file(tmp_path: Path) -> None:
    with pytest.raises(AgentRegistrationError, match="invalid agents config"):
        AgentsConfig.load(tmp_path / "missing.yaml")


def test_empty_agents_config_file(tmp_path: Path) -> None:
    path = tmp_path / "agents.yaml"
    path.write_text("")
    assert AgentsConfig.load(path) == AgentsConfig()
