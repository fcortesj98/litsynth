# 0004. Agent contract and plug-in mechanism

- **Status:** accepted
- **Date:** 2026-12-03

## Context

litsynth is a pipeline of specialized agents (search, screening, retrieval, extraction,
synthesis, verification), and new ones such as a methodology critic or a contradiction finder
must be addable without editing the core graph. Agents must be testable without network access
or a real LLM, and data between agents must be typed.

## Decision

**Contract.** An agent is a class that satisfies the `litsynth.agents.Agent` protocol:

- Class attributes `name` (snake_case, unique), `description`, `input_model` and `output_model`
  (Pydantic models), and `needs_llm` (bool).
- `__init__(deps: AgentDeps)`. `AgentDeps` carries the settings, an optional chat model, tools
  and callbacks. Agents receive everything this way (dependency injection) and never import
  models, clients or settings globally.
- `async __call__(data) -> output_model`. Agents are **async-only**, because LangGraph nodes and
  MCP tools are async. A deterministic agent simply awaits nothing.

**Base class.** `BaseAgent[InT, OutT]` implements the protocol:

- `input_model` and `output_model` are derived from its type parameters.
- Subclasses implement only `async run(data: InT) -> OutT`.
- `__call__` validates the input at the boundary (a model instance or a mapping, with unknown
  fields rejected) and checks the output type, raising `AgentInputError` or `AgentOutputError`.

Untyped dicts never cross an agent boundary.

**Plug-ins.**

- Agents are discovered from the Python entry point group `litsynth.agents`. Built-in agents use
  it too, so there is one mechanism for core and third-party agents.
- Which discovered agents are active is set in `config/agents.yaml` (`enabled` / `disabled`).
  Naming an unknown agent there is an error, to catch typos.
- `AgentRegistry.build(name, deps)` fails fast with `AgentDependencyError` when an agent that
  needs an LLM gets none.

**Contract checks.** `litsynth.testing.contract.check_agent_contract` ships with the package.
The contract test suite runs it on every installed agent, so a new agent is covered as soon as
it is registered. Third-party packages can call it in their own tests.

## Consequences

- Adding an agent means adding a package and an entry point, then optionally listing it in
  `config/agents.yaml`. No core file changes.
- Async-only keeps one calling convention across the graph, at the cost of `async def` in
  agents that do no I/O.
- Agent input and output models must set `extra="forbid"`. The contract check enforces this,
  which also keeps LLM structured-output schemas strict.
- Entry points require the package to be installed (`uv sync` does this for the project itself).
  Tests that need ad-hoc agents register them on a fresh `AgentRegistry` instead.
