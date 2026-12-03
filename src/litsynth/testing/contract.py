"""Reusable agent contract checks.

Use in a test::

    def test_my_agent_contract():
        check_agent_contract(MyAgent, registry=AgentRegistry.from_config())
"""

from typing import Any

from litsynth.agents.registry import AgentRegistry, validate_agent_class
from litsynth.core.errors import AgentRegistrationError


def check_agent_contract(agent_cls: Any, registry: AgentRegistry | None = None) -> None:
    """Raise `AssertionError` with a readable message if ``agent_cls`` breaks the contract.

    Checks that the class is a valid agent, that its input and output models reject unknown
    fields and produce a JSON schema, and (with ``registry``) that it is registered under its
    name.
    """
    try:
        validate_agent_class(agent_cls)
    except AgentRegistrationError as error:
        raise AssertionError(str(error)) from error

    for attr in ("input_model", "output_model"):
        model = getattr(agent_cls, attr)
        if model.model_config.get("extra") != "forbid":
            raise AssertionError(
                f"{agent_cls.__qualname__}.{attr} ({model.__name__}) must set extra='forbid'"
            )
        try:
            model.model_json_schema()
        except Exception as error:
            raise AssertionError(
                f"{agent_cls.__qualname__}.{attr} ({model.__name__}) has no JSON schema: {error}"
            ) from error

    if registry is not None:
        try:
            registered = registry.get(agent_cls.name)
        except AgentRegistrationError as error:
            raise AssertionError(str(error)) from error
        if registered is not agent_cls:
            raise AssertionError(
                f"registry maps {agent_cls.name!r} to {registered.__qualname__}, "
                f"not {agent_cls.__qualname__}"
            )
