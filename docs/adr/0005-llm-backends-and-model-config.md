# 0005. LLM backends and model configuration

- **Status:** accepted
- **Date:** 2026-12-03

## Context

Agents need chat models, but the project must not depend on one provider. It has to work with
any OpenAI-compatible endpoint (a LiteLLM proxy, a hosted provider) and with open-weight models
served locally by Ollama, switchable by configuration alone. Each agent may need a different
model, for example a cheap local model for high-volume screening. Hosted usage costs money, so
every hosted call must be priced for the per-run cost cap (ADR 0006). This is a public
repository, so endpoints, keys, model names and prices must never be committed.

## Decision

- **Two backends**, built with LangChain's `init_chat_model`:
  - `openai_compatible`: `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`.
  - `ollama`: `OLLAMA_BASE_URL`, with the model named in config.

  Adding a backend means adding a `Backend` value and a builder in `litsynth.llm.factory`.
- **`config/models.yaml`** (committed) holds a `default` spec (`backend`, `model`,
  `temperature`, `max_tokens`, `timeout`, `max_retries`) and optional per-agent overrides. Unset
  override fields inherit from `default`. An override that switches backend does not inherit the
  default's model name.
- **Sampling parameters are sent only when set.** `temperature` (and `max_tokens`) default to
  unset, so each model uses its own default. Reasoning models served through OpenAI-compatible
  gateways typically reject any temperature other than their default while reasoning is active,
  so a global `temperature: 0` would break them. Agents that need deterministic output set it
  explicitly for a model that supports it.
- **Environment-specific values live only in `.env`**: endpoint, key, model name, prices.
  `config/models.yaml` contains no such values.
- **Prices are required for the hosted backend.** `LLM_PRICE_INPUT_PER_MTOK` and
  `LLM_PRICE_OUTPUT_PER_MTOK` (USD per 1M tokens, as `Decimal`) must be set, otherwise building
  the model fails with `LLMConfigError`. A missing price can therefore never silently disable the
  cost cap. Ollama models are priced at zero.
- **`build_chat_model(spec, settings) -> ResolvedModel`** returns the chat model together with
  its resolved model name and `ModelPricing`, which the usage tracker needs. Agents only ever see
  the `BaseChatModel`, injected through `AgentDeps`.
- **Authentication errors** (HTTP 401/403) from any backend become `LLMAuthenticationError`,
  with a message telling the user to check or renew `LLM_API_KEY`. `BaseAgent.__call__` applies
  this through `translate_llm_errors()`. It catches LangChain's provider-agnostic
  `ModelAuthenticationError` / `ModelPermissionDeniedError`, with OpenAI SDK, `httpx` and
  `ollama` errors as a fallback.
- **Live checks** are integration tests (`-m integration`) that send one tiny prompt. They are
  skipped when the backend isn't configured and never run in CI.

## Consequences

- Switching an agent to a local model is a two-line YAML change.
- Using the hosted endpoint requires setting its prices once. This is intentional friction.
- Model prices are per endpoint, not per model. If different hosted models with different prices
  are needed at the same time, the price settings will have to move into per-model
  configuration, in a later ADR.
- Unit tests cannot mock the OpenAI SDK's HTTP layer with respx, because `openai>=3` uses
  `httpx2`. Error handling is therefore tested by raising real SDK error objects and with fake
  chat models.
