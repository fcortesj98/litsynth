# CLAUDE.md — litsynth

Persistent instructions for Claude Code. Read this at the start of every session.

## Project

litsynth is a multi-agent system that searches scholarly and web sources (open APIs and
API-key-authenticated publisher APIs) through MCP servers, screens and evaluates papers,
retrieves full text, extracts and summarizes evidence, and writes a cited, verified synthesis.
New agents must be attachable without modifying the core.

The roadmap lives in `docs/ROADMAP.md`. Architecture decisions live in `docs/adr/`.

## Stack

- Python 3.12, managed with `uv` (never pip directly)
- Orchestration: LangGraph; Deep Agents only inside specific nodes for open-ended exploration
- MCP: `langchain-mcp-adapters` (`MultiServerMCPClient`) as client; custom servers built with FastMCP 3
- LLMs: provider-agnostic factory built on `init_chat_model`, with the model for each agent set in
  `config/models.yaml`, never hard-coded. Two backends must be supported and switchable by config alone:
  - **Any OpenAI-compatible endpoint** (e.g. a LiteLLM proxy or a hosted provider), configured only
    through `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`. Model prices per token are configuration, not code.
  - **Open-weight models**: served locally by Ollama (e.g. Qwen or Gemma families), for high-volume
    steps, offline work, or when the hosted budget is exhausted.
  - **Embeddings**: a local open-weight embedding model (sentence-transformers or Ollama), so the
    system never depends on a hosted embeddings endpoint.
- Budget rules: track tokens and cost per agent and per run; enforce a configurable per-run cost cap that
  stops the run cleanly with a clear message; screen on abstracts and fetch full text only for the
  shortlist; keep system prompts stable and at the start of each request so provider prompt caching works.
- Data models: Pydantic v2; settings via `pydantic-settings` and `.env`
- Storage: SQLite paper registry; vector store behind an interface
- Quality: ruff (lint + format), mypy (strict on `src/`), pytest, pytest-asyncio, respx, pytest-cov

## Layout

```
src/litsynth/
  core/         # domain models (Paper, Evidence, Report), settings, logging, errors
  sources/      # MCP client config + thin direct API clients
  mcp_servers/  # custom FastMCP servers (e.g. fulltext resolver)
  agents/       # one subpackage per agent + base contract + registry
  graph/        # LangGraph state, nodes, wiring, checkpointing
  storage/      # paper registry, vector store
  cli.py
tests/
  unit/  integration/  contract/  evals/  fixtures/
docs/
  ROADMAP.md  ARCHITECTURE.md  adr/
```

## Agent contract (applies to every agent)

- Lives in `src/litsynth/agents/<name>/` with its own `README.md`.
- Declares typed Pydantic `Input` and `Output` models; never passes untyped dicts between agents.
- Implements the base `Agent` protocol and is registered in the agent registry (config or entry point),
  so it can be added or removed without editing graph code.
- Receives its LLM and tools by dependency injection, never by global import, so tests can inject fakes.
- Deterministic work (dedupe, filtering, DOI routing, scoring arithmetic) is plain Python, not LLM calls.

## Testing rules (non-negotiable)

Every module and agent ships with tests in the same PR:

1. **Unit tests**: no network, no real LLM. Mock HTTP with respx; use LangChain fake chat models
   (e.g. `GenericFakeChatModel`) for agents; test MCP servers with FastMCP's in-memory client.
2. **Contract tests**: each agent's Input/Output schemas validate, and the agent is discoverable via the registry.
3. **Integration tests**: marked `@pytest.mark.integration`; hit real APIs or models; skipped automatically
   when required keys or services are missing. Never run in default CI.
4. **Evals**: marked `@pytest.mark.eval`; small golden datasets in `tests/evals/` measuring quality
   (screening precision/recall, citation faithfulness). Run manually or on schedule, not on every PR.

Coverage on `src/` must stay at or above 85%. Recorded fixtures go in `tests/fixtures/`, never live responses in unit tests.

Run before every commit:
```
uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest -m "not integration and not eval"
```

## Git workflow

- Never commit to `main`. One feature branch per roadmap step: `feat/<phase>-<short-name>`, `fix/...`, `chore/...`.
- Small, reviewable PRs (aim for under ~400 changed lines excluding fixtures). Split larger steps.
- Conventional commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`, `refactor:`).
- Open PRs with `gh pr create`, filling in the PR template (summary, how it was tested, checklist).
- **Never merge PRs yourself.** Stop after opening a PR and wait for human review.
- After a PR is merged: pull `main`, update `docs/ROADMAP.md` status, then start the next step on a new branch.

## Working style

- Start each roadmap step in plan mode: propose the design, files and tests, and wait for approval.
- Write tests alongside or before the implementation.
- Record non-obvious design choices as a short ADR in `docs/adr/NNNN-title.md`.
- If a step turns out larger or different than planned, stop and say so instead of expanding scope.

## Secrets, licensing and safety

- This is a **public repository**. Never commit secrets, internal hostnames or URLs, organization names,
  personal budgets, or any environment-specific values. Those belong only in `.env` and `CLAUDE.local.md`,
  which must both be in `.gitignore`.
- Keep `.env.example` updated with every new variable, using generic placeholders only
  (e.g. `LLM_BASE_URL=https://your-openai-compatible-endpoint/v1`, `LLM_API_KEY=`, `LLM_MODEL=`, `OLLAMA_BASE_URL=`).
- Unit tests never call a real LLM. Integration tests and evals call a real model only when `LLM_API_KEY`
  is set, and run locally, never in CI; never add LLM keys to GitHub secrets. Keep eval datasets small.
- On authentication errors from the LLM endpoint (expired or revoked key), fail with a clear message
  telling the user to check or renew their key.
- All publisher/API keys are optional: features degrade gracefully (e.g. "abstract only") when a key is missing.
- Respect publisher TDM terms and rate limits (e.g. Wiley 3 req/s). Implement rate limiting and backoff in clients.
- Never add Sci-Hub or other unauthorized full-text routes, even if an MCP server offers them; disable them in config.
- Include a contact email in API user agents where providers ask for one (OpenAlex, Unpaywall).
