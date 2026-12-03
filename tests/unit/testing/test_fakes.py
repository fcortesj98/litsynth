from decimal import Decimal

import pytest
from langchain_core.messages import AIMessage
from pydantic import BaseModel, ConfigDict

from litsynth.agents.base import BaseAgent
from litsynth.core.errors import BudgetExceededError
from litsynth.llm.factory import ModelPricing
from litsynth.llm.prompts import build_messages
from litsynth.llm.usage import UsageTracker
from litsynth.testing.fakes import fake_chat_model, fake_deps, token_usage


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    text: str


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    text: str


class AskAgent(BaseAgent[Question, Answer]):
    name = "ask"
    description = "Asks its LLM a question."
    needs_llm = True

    async def run(self, data: Question) -> Answer:
        reply = await self.llm.ainvoke(build_messages("Answer briefly.", data.text))
        return Answer(text=str(reply.content))


def test_token_usage() -> None:
    assert token_usage(10, 5) == {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    assert token_usage(10, 5, cached=4)["input_token_details"] == {"cache_read": 4}


def test_fake_chat_model_replies_in_order_with_usage() -> None:
    custom = AIMessage(content="custom")
    llm = fake_chat_model(["one", custom], usage=token_usage(3, 1))
    first = llm.invoke("hi")
    assert isinstance(first, AIMessage)
    assert first.content == "one"
    assert first.usage_metadata == token_usage(3, 1)
    assert llm.invoke("again").content == "custom"


def test_fake_deps_defaults() -> None:
    deps = fake_deps()
    assert deps.llm is None
    assert deps.tools == ()
    assert deps.callbacks == ()


async def test_agent_usage_is_tracked_end_to_end() -> None:
    pricing = ModelPricing(input_per_mtok=Decimal(1), output_per_mtok=Decimal(2))
    tracker = UsageTracker(cap_usd=Decimal("0.001"))
    llm = fake_chat_model(["42", "43"], usage=token_usage(400, 300))
    agent = AskAgent(fake_deps(llm=llm, callbacks=[tracker.handler("ask", pricing)]))

    assert await agent({"text": "meaning of life?"}) == Answer(text="42")
    assert tracker.summary().agents["ask"].cost_usd == Decimal("0.001")

    with pytest.raises(BudgetExceededError, match="'ask'"):
        await agent({"text": "and now?"})
    assert llm.callbacks is None  # the injected model itself is left untouched
