"""The agent contract.

An agent is a class with typed Pydantic input and output models and an async ``__call__``. It
receives everything it uses (LLM, tools, settings, callbacks) through `AgentDeps` when it is
built, never through global imports, so tests can inject fakes.

Most agents subclass `BaseAgent`, which derives ``input_model`` / ``output_model`` from its
type parameters and validates data at the boundary::

    class Screener(BaseAgent[ScreeningInput, ScreeningOutput]):
        name = "screening"
        description = "Scores papers against inclusion criteria."
        needs_llm = True

        async def run(self, data: ScreeningInput) -> ScreeningOutput: ...
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar, Protocol, get_args, get_origin, runtime_checkable

from langchain_core.callbacks import BaseCallbackHandler, BaseCallbackManager
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict, ValidationError

from litsynth.core.errors import AgentDependencyError, AgentInputError, AgentOutputError
from litsynth.core.settings import Settings
from litsynth.llm.errors import translate_llm_errors
from litsynth.sources.base import SourcePoolFactory


class AgentDeps(BaseModel):
    """Everything an agent may use, injected when the agent is built."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True, extra="forbid")

    settings: Settings
    llm: BaseChatModel | None = None
    tools: tuple[BaseTool, ...] = ()
    callbacks: tuple[BaseCallbackHandler, ...] = ()
    sources: SourcePoolFactory | None = None


@runtime_checkable
class Agent(Protocol):
    """What the registry and the graph rely on. `BaseAgent` implements it."""

    name: ClassVar[str]
    description: ClassVar[str]
    input_model: ClassVar[type[BaseModel]]
    output_model: ClassVar[type[BaseModel]]
    needs_llm: ClassVar[bool]

    def __init__(self, deps: AgentDeps) -> None: ...

    async def __call__(self, data: BaseModel | Mapping[str, Any]) -> BaseModel: ...


class BaseAgent[InT: BaseModel, OutT: BaseModel](ABC):
    """Convenience base class: typed `run` plus input/output validation in `__call__`."""

    name: ClassVar[str]
    description: ClassVar[str]
    input_model: ClassVar[type[BaseModel]]
    output_model: ClassVar[type[BaseModel]]
    needs_llm: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for base in getattr(cls, "__orig_bases__", ()):
            if get_origin(base) is BaseAgent:
                input_model, output_model = get_args(base)
                if isinstance(input_model, type) and "input_model" not in cls.__dict__:
                    cls.input_model = input_model
                if isinstance(output_model, type) and "output_model" not in cls.__dict__:
                    cls.output_model = output_model

    def __init__(self, deps: AgentDeps) -> None:
        self.deps = deps
        self._llm: BaseChatModel | None = None

    @property
    def llm(self) -> BaseChatModel:
        """The injected chat model, with ``deps.callbacks`` attached; raises if none was provided.

        Attaching the callbacks to the model means every call it makes is tracked (e.g. by the
        usage tracker), whichever way the agent invokes it.
        """
        if self.deps.llm is None:
            raise AgentDependencyError(f"agent {self.name!r} needs an LLM but none was injected")
        if not self.deps.callbacks:
            return self.deps.llm
        if self._llm is None:
            self._llm = _with_callbacks(self.deps.llm, self.deps.callbacks)
        return self._llm

    @abstractmethod
    async def run(self, data: InT) -> OutT:
        """Do the agent's work on validated input."""

    async def __call__(self, data: BaseModel | Mapping[str, Any]) -> OutT:
        """Validate ``data`` against ``input_model``, run, and check the result type.

        Authentication failures from any LLM backend surface as `LLMAuthenticationError`.
        """
        validated = self._validate_input(data)
        with translate_llm_errors():
            result = await self.run(validated)
        if not isinstance(result, self.output_model):
            raise AgentOutputError(
                f"agent {self.name!r} returned {type(result).__name__}, "
                f"expected {self.output_model.__name__}"
            )
        return result

    def _validate_input(self, data: BaseModel | Mapping[str, Any]) -> InT:
        if isinstance(data, self.input_model):
            return data  # type: ignore[return-value]  # input_model is InT by construction
        if isinstance(data, BaseModel):
            raise AgentInputError(
                f"agent {self.name!r} expects {self.input_model.__name__}, "
                f"got {type(data).__name__}"
            )
        try:
            return self.input_model.model_validate(data)  # type: ignore[return-value]
        except ValidationError as error:
            raise AgentInputError(f"invalid input for agent {self.name!r}: {error}") from error


def _with_callbacks(
    model: BaseChatModel, handlers: tuple[BaseCallbackHandler, ...]
) -> BaseChatModel:
    """A shallow copy of ``model`` that also runs ``handlers`` on every call."""
    existing = model.callbacks
    if isinstance(existing, BaseCallbackManager):
        manager = existing.copy()
        for handler in handlers:
            manager.add_handler(handler, inherit=True)
        return model.model_copy(update={"callbacks": manager})
    return model.model_copy(update={"callbacks": [*(existing or ()), *handlers]})
