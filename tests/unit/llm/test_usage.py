import logging
from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, Generation, LLMResult
from langchain_core.runnables import Runnable

from litsynth.core.errors import BudgetExceededError
from litsynth.llm.factory import FREE, ModelPricing
from litsynth.llm.usage import AgentUsage, UsageReport, UsageTracker
from litsynth.testing.fakes import fake_chat_model, token_usage

PRICED = ModelPricing(input_per_mtok=Decimal("0.10"), output_per_mtok=Decimal("0.50"))
# 1M input + 1M output tokens at PRICED cost $0.60.
BIG = token_usage(1_000_000, 1_000_000)


def tracked(
    tracker: UsageTracker,
    agent: str,
    pricing: ModelPricing,
    replies: int,
    usage: UsageMetadata | None = None,
) -> Runnable[Any, BaseMessage]:
    llm = fake_chat_model([f"reply {i}" for i in range(replies)], usage=usage)
    return llm.with_config(callbacks=[tracker.handler(agent, pricing)])


async def test_totals_per_agent_and_per_run() -> None:
    tracker = UsageTracker(cap_usd=Decimal("10"))
    screening = tracked(tracker, "screening", PRICED, 2, usage=token_usage(2_000, 1_000))
    synthesis = tracked(
        tracker, "synthesis", PRICED, 1, usage=token_usage(10_000, 4_000, cached=6_000)
    )

    await screening.ainvoke("a")
    screening.invoke("b")
    await synthesis.ainvoke("c")

    report = tracker.summary()
    assert report.agents["screening"] == AgentUsage(
        calls=2, input_tokens=4_000, output_tokens=2_000, cost_usd=Decimal("0.0014")
    )
    assert report.agents["synthesis"].cached_input_tokens == 6_000
    assert report.agents["synthesis"].cost_usd == Decimal("0.003")
    assert report.total.calls == 3
    assert report.total.cost_usd == Decimal("0.0044")
    assert tracker.spent_usd == Decimal("0.0044")
    assert report.remaining_usd == Decimal("9.9956")


async def test_cap_refuses_the_next_call_before_it_is_sent() -> None:
    tracker = UsageTracker(cap_usd=Decimal("0.50"))
    llm = fake_chat_model(["first", "never sent"], usage=BIG)
    bound = llm.with_config(callbacks=[tracker.handler("screening", PRICED)])

    await bound.ainvoke("a")  # starts under the cap, ends at $0.60
    with pytest.raises(BudgetExceededError) as caught:
        await bound.ainvoke("b")

    error = caught.value
    assert (error.cap_usd, error.spent_usd, error.agent) == (
        Decimal("0.50"),
        Decimal("0.6"),
        "screening",
    )
    assert "LITSYNTH_RUN_COST_CAP_USD" in str(error)
    assert tracker.summary().total.calls == 1
    assert next(llm.messages).content == "never sent"  # the refused call consumed nothing


def test_cap_is_shared_by_all_agents() -> None:
    tracker = UsageTracker(cap_usd=Decimal("0.50"))
    tracked(tracker, "screening", PRICED, 1, usage=BIG).invoke("a")
    with pytest.raises(BudgetExceededError, match="'synthesis'"):
        tracked(tracker, "synthesis", PRICED, 1, usage=BIG).invoke("b")


def test_zero_cap_refuses_hosted_but_allows_local_models() -> None:
    tracker = UsageTracker(cap_usd=Decimal(0))
    with pytest.raises(BudgetExceededError):
        tracked(tracker, "hosted", PRICED, 1, usage=BIG).invoke("a")
    local = tracked(tracker, "local", FREE, 2, usage=BIG)
    local.invoke("a")
    local.invoke("b")
    assert tracker.summary().agents["local"].calls == 2
    assert tracker.spent_usd == 0


def test_local_models_still_run_after_the_cap_is_reached() -> None:
    tracker = UsageTracker(cap_usd=Decimal("0.10"))
    tracked(tracker, "hosted", PRICED, 1, usage=BIG).invoke("a")
    assert tracked(tracker, "local", FREE, 1).invoke("b").content == "reply 0"


def test_response_without_usage_is_counted_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    tracker = UsageTracker(cap_usd=Decimal(1))
    with caplog.at_level(logging.WARNING, logger="litsynth.llm.usage"):
        tracked(tracker, "screening", PRICED, 1).invoke("a")
        tracked(tracker, "local", FREE, 1).invoke("b")
    report = tracker.summary()
    assert report.agents["screening"] == AgentUsage(calls=1, calls_without_usage=1)
    assert report.agents["local"].calls_without_usage == 1
    assert [r.getMessage() for r in caplog.records] == [
        "agent 'screening': LLM response carried no token usage; its cost is not counted"
    ]


def test_non_chat_generations_are_ignored() -> None:
    tracker = UsageTracker(cap_usd=Decimal(1))
    handler = tracker.handler("legacy", PRICED)
    message = AIMessage(content="x", usage_metadata=token_usage(1_000_000, 0))
    result = LLMResult(generations=[[Generation(text="ignored"), ChatGeneration(message=message)]])
    handler.on_llm_end(result, run_id=uuid4())
    assert tracker.summary().agents["legacy"].cost_usd == Decimal("0.1")


def test_empty_report() -> None:
    report = UsageTracker(cap_usd=Decimal("2")).summary()
    assert report == UsageReport(cap_usd=Decimal("2"), agents={})
    assert report.total == AgentUsage()
    assert report.remaining_usd == Decimal("2")


def test_overspent_report_has_nothing_remaining() -> None:
    report = UsageReport(cap_usd=Decimal(1), agents={"a": AgentUsage(cost_usd=Decimal(2))})
    assert report.remaining_usd == 0


def test_negative_cap_is_rejected() -> None:
    with pytest.raises(ValueError, match="cap_usd"):
        UsageTracker(cap_usd=Decimal("-1"))
