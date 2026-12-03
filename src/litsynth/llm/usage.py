"""Token and cost tracking with a per-run cost cap.

One `UsageTracker` per run holds the totals and the cap. Each agent gets its own callback
handler from `UsageTracker.handler`, bound to the agent's name and its model's pricing, so no
metadata guessing is needed to attribute a call::

    tracker = UsageTracker(cap_usd=settings.run_cost_cap_usd)
    resolved = build_chat_model(models.spec_for("screening"), settings)
    deps = AgentDeps(
        settings=settings,
        llm=resolved.chat_model,
        callbacks=(tracker.handler("screening", resolved.pricing),),
    )

Before every call to a priced model, the handler refuses with `BudgetExceededError` if the run
has already spent the cap. See ``docs/adr/0006-cost-tracking-and-budget-cap.md``.
"""

import logging
from decimal import Decimal
from threading import Lock
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from pydantic import BaseModel, ConfigDict, Field

from litsynth.core.errors import BudgetExceededError
from litsynth.llm.factory import FREE, ModelPricing

logger = logging.getLogger(__name__)


class AgentUsage(BaseModel):
    """Usage and cost for one agent (or the whole run)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = Field(default=0, description="Included in input_tokens.")
    calls_without_usage: int = Field(
        default=0, description="Calls whose response carried no token usage, so cost is unknown."
    )
    cost_usd: Decimal = Decimal(0)

    def __add__(self, other: "AgentUsage") -> "AgentUsage":
        return AgentUsage(
            calls=self.calls + other.calls,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            calls_without_usage=self.calls_without_usage + other.calls_without_usage,
            cost_usd=self.cost_usd + other.cost_usd,
        )


class UsageReport(BaseModel):
    """Snapshot of a run's usage, per agent and in total."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cap_usd: Decimal
    agents: dict[str, AgentUsage]

    @property
    def total(self) -> AgentUsage:
        return sum(self.agents.values(), AgentUsage())

    @property
    def remaining_usd(self) -> Decimal:
        return max(self.cap_usd - self.total.cost_usd, Decimal(0))


class UsageTracker:
    """Per-run ledger shared by every agent's `UsageCallback`. Thread-safe."""

    def __init__(self, cap_usd: Decimal) -> None:
        if cap_usd < 0:
            raise ValueError("cap_usd must be >= 0")
        self.cap_usd = cap_usd
        self._lock = Lock()
        self._agents: dict[str, AgentUsage] = {}

    def handler(self, agent: str, pricing: ModelPricing) -> "UsageCallback":
        """A callback handler that charges ``agent``'s calls to this run at ``pricing``."""
        return UsageCallback(self, agent, pricing)

    @property
    def spent_usd(self) -> Decimal:
        with self._lock:
            return sum((usage.cost_usd for usage in self._agents.values()), Decimal(0))

    def check_budget(self, agent: str, pricing: ModelPricing) -> None:
        """Raise `BudgetExceededError` if a priced call would start with the cap already spent.

        Free (local) models are never refused.
        """
        if pricing == FREE:
            return
        spent = self.spent_usd
        if spent >= self.cap_usd:
            raise BudgetExceededError(self.cap_usd, spent, agent)

    def record(self, agent: str, usage: AgentUsage) -> None:
        with self._lock:
            self._agents[agent] = self._agents.get(agent, AgentUsage()) + usage

    def summary(self) -> UsageReport:
        with self._lock:
            return UsageReport(cap_usd=self.cap_usd, agents=dict(self._agents))


class UsageCallback(BaseCallbackHandler):
    """LangChain callback that enforces the cap and records usage for one agent.

    ``raise_error`` makes LangChain propagate `BudgetExceededError` instead of logging it, and
    ``run_inline`` keeps the check on the caller's thread, before the request is sent.
    """

    raise_error = True
    run_inline = True

    def __init__(self, tracker: UsageTracker, agent: str, pricing: ModelPricing) -> None:
        self.tracker = tracker
        self.agent = agent
        self.pricing = pricing

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self.tracker.check_budget(self.agent, self.pricing)

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        self.tracker.record(self.agent, self._usage_of(response))

    def _usage_of(self, response: LLMResult) -> AgentUsage:
        input_tokens = output_tokens = cached = 0
        found = False
        for generations in response.generations:
            for generation in generations:
                if not isinstance(generation, ChatGeneration):
                    continue
                metadata = getattr(generation.message, "usage_metadata", None)
                if not metadata:
                    continue
                found = True
                input_tokens += metadata.get("input_tokens", 0)
                output_tokens += metadata.get("output_tokens", 0)
                cached += metadata.get("input_token_details", {}).get("cache_read", 0) or 0
        if not found:
            if self.pricing != FREE:
                logger.warning(
                    "agent %r: LLM response carried no token usage; its cost is not counted",
                    self.agent,
                )
            return AgentUsage(calls=1, calls_without_usage=1)
        return AgentUsage(
            calls=1,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached,
            cost_usd=self.pricing.cost(input_tokens, output_tokens),
        )
