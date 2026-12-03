"""Fake chat models and dependencies for unit tests: no network, no real LLM.

``fake_chat_model`` replies with canned messages that carry token usage, so cost tracking can be
tested end to end::

    llm = fake_chat_model(["first reply", "second reply"], usage=token_usage(100, 20))
    deps = fake_deps(llm=llm)
"""

from collections.abc import Iterable

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.messages.ai import InputTokenDetails, UsageMetadata
from langchain_core.tools import BaseTool

from litsynth.agents.base import AgentDeps
from litsynth.core.settings import Settings


def token_usage(input_tokens: int, output_tokens: int, *, cached: int = 0) -> UsageMetadata:
    """Token usage as LangChain chat models report it; ``cached`` is part of the input."""
    metadata = UsageMetadata(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )
    if cached:
        metadata["input_token_details"] = InputTokenDetails(cache_read=cached)
    return metadata


def fake_chat_model(
    responses: Iterable[str | AIMessage], *, usage: UsageMetadata | None = None
) -> GenericFakeChatModel:
    """A chat model returning ``responses`` in order (one per call).

    String responses become ``AIMessage``s carrying ``usage``, if given. ``AIMessage`` responses
    are returned as they are.
    """
    messages = [
        AIMessage(content=reply, usage_metadata=usage) if isinstance(reply, str) else reply
        for reply in responses
    ]
    return GenericFakeChatModel(messages=iter(messages))


def fake_deps(
    *,
    llm: BaseChatModel | None = None,
    settings: Settings | None = None,
    tools: Iterable[BaseTool] = (),
    callbacks: Iterable[BaseCallbackHandler] = (),
) -> AgentDeps:
    """`AgentDeps` for tests. Default settings ignore ``.env``, so local secrets never leak in."""
    return AgentDeps(
        settings=settings if settings is not None else Settings(_env_file=None),
        llm=llm,
        tools=tuple(tools),
        callbacks=tuple(callbacks),
    )
