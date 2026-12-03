from typing import Any

import httpx
import httpx2
import ollama
import openai
import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.exceptions import ModelAuthenticationError, ModelPermissionDeniedError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult

from litsynth.agents.base import AgentDeps, BaseAgent
from litsynth.core.errors import LLMAuthenticationError
from litsynth.core.settings import Settings
from litsynth.llm.errors import translate_llm_errors
from litsynth.testing.agents import EchoInput, EchoOutput


def openai_error(cls: type[openai.APIStatusError], status: int) -> openai.APIStatusError:
    # openai>=3 sends requests with httpx2, so its errors carry httpx2 responses.
    request = httpx2.Request("POST", "https://llm.example.test/v1/chat/completions")
    return cls("rejected", response=httpx2.Response(status, request=request), body=None)


def http_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://ollama.example.test/api/chat")
    return httpx.HTTPStatusError("x", request=request, response=httpx.Response(status))


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (ModelAuthenticationError("expired"), 401),
        (ModelPermissionDeniedError("model not allowed"), 403),
        (openai_error(openai.AuthenticationError, 401), 401),
        (openai_error(openai.PermissionDeniedError, 403), 403),
        (http_error(401), 401),
        (http_error(403), 403),
        (ollama.ResponseError("unauthorized", status_code=401), 401),
    ],
)
def test_unauthorized_errors_are_translated(error: Exception, status: int) -> None:
    expected = pytest.raises(LLMAuthenticationError, match="check or renew LLM_API_KEY")
    with expected as info, translate_llm_errors():
        raise error
    assert f"HTTP {status}" in str(info.value)
    assert info.value.__cause__ is error


@pytest.mark.parametrize(
    "error",
    [
        openai_error(openai.BadRequestError, 400),
        http_error(500),
        ollama.ResponseError("model not found", status_code=404),
        ValueError("unrelated"),
    ],
)
def test_other_errors_pass_through(error: Exception) -> None:
    with pytest.raises(type(error)) as info, translate_llm_errors():
        raise error
    assert info.value is error


class RaisingChatModel(BaseChatModel):
    """A chat model whose every call fails with ``error``."""

    error: Exception

    @property
    def _llm_type(self) -> str:
        return "raising"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise self.error


class CallsModel(BaseAgent[EchoInput, EchoOutput]):
    name = "calls_model"
    description = "Sends its input to the model."
    needs_llm = True

    async def run(self, data: EchoInput) -> EchoOutput:
        return EchoOutput(text=str((await self.llm.ainvoke(data.text)).content))


async def test_agents_translate_auth_errors() -> None:
    llm = RaisingChatModel(error=ModelAuthenticationError("key revoked"))
    agent = CallsModel(AgentDeps(settings=Settings(_env_file=None), llm=llm))
    with pytest.raises(LLMAuthenticationError, match="expired, revoked"):
        await agent({"text": "hi"})
