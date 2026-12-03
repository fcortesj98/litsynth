"""Contract tests: every installed agent meets the agent contract.

New agents are covered automatically once they are registered under the ``litsynth.agents``
entry point group.
"""

from importlib.metadata import EntryPoint

import pytest
from pydantic import BaseModel

from litsynth.agents.base import BaseAgent
from litsynth.agents.registry import ENTRY_POINT_GROUP, AgentRegistry
from litsynth.testing.agents import EchoAgent, EchoInput, EchoOutput
from litsynth.testing.contract import check_agent_contract

INSTALLED = AgentRegistry.from_config()


@pytest.mark.parametrize("name", INSTALLED.names() or [pytest.param(None, id="none-installed")])
def test_installed_agents_meet_contract(name: str | None) -> None:
    if name is None:
        pytest.skip("no agents installed yet (Phase 3 adds the first ones)")
    check_agent_contract(INSTALLED.get(name), registry=INSTALLED)


def test_reference_agent_meets_contract() -> None:
    registry = AgentRegistry()
    registry.discover([EntryPoint("echo", "litsynth.testing.agents:EchoAgent", ENTRY_POINT_GROUP)])
    check_agent_contract(EchoAgent, registry=registry)


class Loose(BaseModel):
    text: str


class LooseAgent(BaseAgent[Loose, EchoOutput]):
    name = "loose"
    description = "Input model accepts extra fields."

    async def run(self, data: Loose) -> EchoOutput:
        return EchoOutput(text=data.text)


def test_contract_without_registry_checks_class_only() -> None:
    check_agent_contract(EchoAgent)


def test_contract_rejects_models_that_allow_extra_fields() -> None:
    with pytest.raises(AssertionError, match=r"input_model \(Loose\) must set extra='forbid'"):
        check_agent_contract(LooseAgent)


def test_contract_rejects_invalid_agent_classes() -> None:
    with pytest.raises(AssertionError, match="not a class"):
        check_agent_contract("echo")


def test_contract_rejects_models_without_json_schema() -> None:
    class Opaque:
        pass

    class OpaqueModel(BaseModel):
        model_config = {"extra": "forbid", "arbitrary_types_allowed": True}
        thing: Opaque

    class OpaqueAgent(BaseAgent[OpaqueModel, EchoOutput]):
        name = "opaque"
        description = "d"

        async def run(self, data: OpaqueModel) -> EchoOutput:
            return EchoOutput(text="")

    with pytest.raises(AssertionError, match="has no JSON schema"):
        check_agent_contract(OpaqueAgent)


def test_contract_checks_registration() -> None:
    with pytest.raises(AssertionError, match="unknown agent 'echo'"):
        check_agent_contract(EchoAgent, registry=AgentRegistry())

    registry = AgentRegistry()
    registry.register(EchoAgent)

    class Impostor(BaseAgent[EchoInput, EchoOutput]):
        name = "echo"
        description = "Same name, different class."

        async def run(self, data: EchoInput) -> EchoOutput:
            return EchoOutput(text=data.text)

    with pytest.raises(AssertionError, match="maps 'echo' to EchoAgent"):
        check_agent_contract(Impostor, registry=registry)
