# 0007. Pipeline stages and stage contracts

- **Status:** accepted; [0016](0016-abstract-lookup.md) adds the optional `enrich` stage
- **Date:** 2026-12-04

## Context

The pipeline runs agents in sequence: search, screen, retrieve, extract, synthesize, verify.
Agents are plug-ins (ADR 0004), so the graph cannot name concrete agents. Yet each step must
receive and return data of a known shape, so that an agent can be replaced without touching
its neighbours. Phase 3 also needs stub agents, which later phases replace one at a time.

## Decision

- **Fixed stages with typed contracts.** `litsynth.agents.stages` defines one input model and
  one output model per stage, and `STAGES` lists them in pipeline order. The research brief
  (`ResearchBrief`: question, subject, domain, inclusion and exclusion criteria, `since`) feeds
  search and screening.
- **Stage-to-agent mapping in configuration.** `config/pipeline.yaml` names the agent for each
  stage. An agent may serve a stage only if its `input_model` is the stage's input model and
  its `output_model` is the stage's output model or a subclass of it. This is checked when the
  pipeline is loaded, so a mismatch fails before any call is made.
- **Deterministic steps stay in the graph.** Deduplication, the screening pre-filter, batching,
  coverage checks and status derivation are plain Python run by graph nodes, not agents.
- **Screening runs twice.** The `screen` stage's agent is called on abstracts, then on the
  full text of the shortlist; `ScreenInput.stage` says which pass it is (ADR 0008).
- **Registry precedence** (an open question in ARCHITECTURE §12): agents are discovered from
  entry points, `config/agents.yaml` enables or disables them, and `config/pipeline.yaml`
  chooses among the enabled ones.

## Consequences

- Replacing a stub with a real agent is a one-line change in `config/pipeline.yaml`.
- Adding a new kind of stage (for example a methodology critic) means adding a contract and a
  graph node: a deliberate core change, unlike adding an agent for an existing stage.
- The contracts are part of the public plug-in interface. Later phases may add fields with
  defaults, but removing or renaming a field breaks third-party agents.
