# 0006. Cost tracking and the per-run budget cap

- **Status:** accepted
- **Date:** 2026-12-03

## Context

Hosted LLM calls cost money, and a single literature run can make hundreds of them (screening
every abstract, extracting from every full text). A run must never spend more than a configured
amount, and when it stops it must say why and keep what it has done. Token usage and cost must
also be visible per agent, to tell which steps to move to a cheaper or local model. Prices come
from configuration (ADR 0005), so the tracker cannot hard-code them.

## Decision

- **One `UsageTracker` per run** holds the cap (`LITSYNTH_RUN_COST_CAP_USD`, a `Decimal` in
  USD, default 1.00) and the per-agent totals: calls, input, output and cached input tokens,
  calls without usage data, and cost.
- **Each agent gets its own callback**, `tracker.handler(agent_name, pricing)`, injected through
  `AgentDeps.callbacks`. Binding the agent name and its model's `ModelPricing` to the handler
  attributes every call exactly, without relying on run metadata or tags.
  `BaseAgent.llm` returns a copy of the injected model with those callbacks attached, so every
  call is tracked however the agent invokes the model.
- **The cap is checked before each call.** In `on_chat_model_start`, a call to a priced model
  is refused with `BudgetExceededError` if the run has already spent the cap. The handler sets
  `raise_error = True`, so LangChain propagates the error, and `run_inline = True`, so the check
  runs before the request is sent. The error carries the cap, the amount spent and the agent,
  and tells the user how to continue. The graph (Phase 3) catches it, ends the run cleanly and
  keeps partial results.
- **Cost is recorded after each call** in `on_llm_end`, from the response's `usage_metadata`,
  priced per 1M tokens in `Decimal`. Cached input tokens are counted and reported, but priced as
  ordinary input tokens: discounts differ by provider, and over-counting keeps the cap safe.
- **Local models are never refused.** Their pricing is zero, so they run even after the cap is
  reached, and a cap of 0 disables hosted calls only. This is how a run continues offline when
  the hosted budget is exhausted.
- **Responses without usage data** are counted in `calls_without_usage`, and a warning is
  logged for priced models, because their cost is unknown.
- **Prompt caching:** `litsynth.llm.build_messages(system, *user_parts)` always puts the stable
  system prompt first and the varying content after it, so providers can reuse the cached
  prefix. Agents keep run-specific values out of their system prompts.
- **Test kit:** `litsynth.testing.fakes` provides `fake_chat_model` (a `GenericFakeChatModel`
  whose replies carry `usage_metadata`), `token_usage` and `fake_deps`, so cost tracking can be
  tested end to end without a real model.

## Consequences

- The cap is checked between calls, not mid-call: the call that crosses the cap completes, so a
  run can overshoot by at most the cost of the calls in flight at that moment. With concurrent
  calls (later phases), the overshoot grows with concurrency. Keeping individual requests small
  (screening on abstracts, full text only for the shortlist) bounds it.
- A model that returns no usage data is not charged. The warning makes this visible; the
  OpenAI-compatible and Ollama integrations both report usage.
- Agents must use `self.llm` (not `self.deps.llm`) for their calls to be tracked.
- `UsageTracker.summary()` returns a `UsageReport` that the CLI (Phase 3) will print and log.
