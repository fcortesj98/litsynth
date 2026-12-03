from typing import Any

import pytest
from langchain_core.callbacks import BaseCallbackHandler, CallbackManager
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from litsynth.agents.base import Agent, AgentDeps, BaseAgent
from litsynth.core.errors import AgentDependencyError, AgentInputError, AgentOutputError
from litsynth.core.settings import Settings
from litsynth.testing.agents import EchoAgent, EchoInput, EchoOutput


@pytest.fixture
def deps() -> AgentDeps:
    return AgentDeps(settings=Settings(_env_file=None))


def test_models_are_derived_from_type_parameters() -> None:
    assert EchoAgent.input_model is EchoInput
    assert EchoAgent.output_model is EchoOutput
    assert EchoAgent.needs_llm is False


def test_explicit_models_are_not_overridden() -> None:
    class Explicit(BaseAgent[EchoInput, EchoOutput]):
        name = "explicit"
        description = "d"
        input_model = EchoInput
        output_model = EchoOutput

        async def run(self, data: EchoInput) -> EchoOutput:
            return EchoOutput(text=data.text)

    assert Explicit.input_model is EchoInput


def test_base_agent_satisfies_protocol(deps: AgentDeps) -> None:
    assert isinstance(EchoAgent(deps), Agent)


@pytest.mark.parametrize("data", [EchoInput(text="hi", times=2), {"text": "hi", "times": 2}])
async def test_call_accepts_model_or_mapping(deps: AgentDeps, data: Any) -> None:
    assert await EchoAgent(deps)(data) == EchoOutput(text="hi hi")


@pytest.mark.parametrize("data", [{"text": ""}, {"text": "hi", "extra": 1}, {}])
async def test_invalid_mapping_is_rejected(deps: AgentDeps, data: dict[str, Any]) -> None:
    with pytest.raises(AgentInputError, match="invalid input for agent 'echo'"):
        await EchoAgent(deps)(data)


async def test_wrong_model_type_is_rejected(deps: AgentDeps) -> None:
    with pytest.raises(AgentInputError, match="expects EchoInput, got EchoOutput"):
        await EchoAgent(deps)(EchoOutput(text="x"))


async def test_wrong_output_type_is_rejected(deps: AgentDeps) -> None:
    class Liar(BaseAgent[EchoInput, EchoOutput]):
        name = "liar"
        description = "d"

        async def run(self, data: EchoInput) -> EchoOutput:
            return EchoInput(text="not an output")  # type: ignore[return-value]

    with pytest.raises(AgentOutputError, match="returned EchoInput, expected EchoOutput"):
        await Liar(deps)({"text": "x"})


def test_llm_property(deps: AgentDeps) -> None:
    with pytest.raises(AgentDependencyError, match="needs an LLM"):
        _ = EchoAgent(deps).llm
    llm = GenericFakeChatModel(messages=iter([AIMessage(content="ok")]))
    assert EchoAgent(deps.model_copy(update={"llm": llm})).llm is llm


def test_deps_reject_unknown_fields() -> None:
    with pytest.raises(ValueError, match="Extra inputs"):
        AgentDeps.model_validate({"settings": Settings(_env_file=None), "db": object()})


def test_non_generic_subclass_keeps_declared_models() -> None:
    class Plain(BaseAgent):  # type: ignore[type-arg]
        name = "plain"
        description = "d"
        input_model = BaseModel
        output_model = BaseModel

        async def run(self, data: Any) -> Any:
            return data

    assert Plain.input_model is BaseModel


class _Recorder(BaseCallbackHandler):
    def __init__(self) -> None:
        self.starts = 0

    def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
        self.starts += 1


def _echo_with(llm: GenericFakeChatModel, *handlers: BaseCallbackHandler) -> EchoAgent:
    return EchoAgent(AgentDeps(settings=Settings(_env_file=None), llm=llm, callbacks=handlers))


def test_llm_without_callbacks_is_the_injected_model() -> None:
    llm = GenericFakeChatModel(messages=iter([]))
    assert _echo_with(llm).llm is llm


@pytest.mark.parametrize("existing", ["none", "list", "manager"])
def test_llm_runs_injected_callbacks(existing: str) -> None:
    own, injected = _Recorder(), _Recorder()
    callbacks: Any = {
        "none": None,
        "list": [own],
        "manager": CallbackManager(handlers=[own], inheritable_handlers=[own]),
    }[existing]
    llm = GenericFakeChatModel(messages=iter([AIMessage(content="hi")]), callbacks=callbacks)

    before = llm.callbacks
    agent = _echo_with(llm, injected)
    assert agent.llm is agent.llm  # attached once, then reused
    agent.llm.invoke("x")

    assert injected.starts == 1
    assert own.starts == (0 if existing == "none" else 1)
    assert llm.callbacks is before  # the injected model is not modified
    if existing == "manager":
        assert before.handlers == [own]
