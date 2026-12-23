# 0014. LLM screening

- **Status:** accepted
- **Date:** 2026-12-15

## Context

The screening method ([ADR 0008](0008-screening-method.md), [screening-method.md](../screening-method.md))
splits the work: the model scores batches of documents, and plain Python derives every status.
Phase 3 built the plain-Python side (pre-filter, batching, coverage check, rules). Phase 7 adds
the agent that asks the model. The cost of a run is dominated by screening: it is the only stage
that calls the model once per batch.

## Decision

- **One agent, `llm_screen`, for both passes.** The system prompt is built from the screening
  method and is identical for every batch and both passes, so providers cache it. The pass
  ("abstracts" or "full text"), the brief and the documents go in the user message.
- **Short labels instead of paper keys.** Documents are labelled `D1`, `D2`... in the prompt.
  Keys such as `title:f831ca5850ff8d5e|2026` are easy for a model to mangle; the labels are
  mapped back to keys in plain Python, after validation.
- **Full text as an excerpt.** On the full-text pass each document's text is cut to 12,000
  characters: the first 9,000 (introduction and method) and the last 3,000 (conclusion), with
  the gap marked. Three documents per batch stay around 10k input tokens.
- **One repair request, then fail.** An answer that is not valid JSON, fails validation or does
  not cover exactly the batch's documents gets one follow-up in the same conversation, showing
  the model what was wrong. A second unusable answer fails the run with `ScreeningError`, naming
  the papers: the method never accepts a partial batch. Budget and authentication errors are
  not retried.
- **JSON in the prompt, not tool calls**, as for the search agents
  ([ADR 0013](0013-search-agents.md)); the shared reader is `litsynth.llm.answers.json_object`.

## Consequences

- A typical run makes a handful of screening calls: one per 20 candidates on abstracts, one per
  3 shortlisted papers on full text.
- The full-text pass sees only part of long papers; results in the middle sections can be
  missed. Phase 8 (chunking and retrieval) can replace the excerpt with the most relevant
  passages.
- `stub_screen` stays available for offline runs and tests.
- Screening quality is measured by a small golden set and eval (Phase 7c).
