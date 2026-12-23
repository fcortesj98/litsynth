# `llm_screen` agent

Scores batches of documents with an LLM, following the 0–5
[screening method](../../../../docs/screening-method.md)
([ADR 0014](../../../../docs/adr/0014-llm-screening.md)). Selected for the `screen` stage in
`config/pipeline.yaml`.

| | |
|---|---|
| Input | `ScreenInput`: the brief, the pass (`abstract` or `full`) and one batch of documents |
| Output | `ScreenOutput`: one `ScreeningJudgement` per document (score, type, subjects, conditions, reason) |
| Dependencies | `AgentDeps.llm` (model set in `config/models.yaml` under `llm_screen`, or the default) |

The graph does the rest in plain Python: batching (`abstract_batch_size`, `full_batch_size`),
the coverage check, and every status, tier and override (`litsynth.screening.rules`).

## Prompt

- The system prompt (`prompt.py`, `SYSTEM_PROMPT`) holds the method: score bands, the four
  conditions, source types, subjects, reason and the JSON format. It is the same for every
  batch and both passes, so providers cache it.
- The user message holds the brief, the pass, and each document labelled `D1`, `D2`...: title,
  year, venue, the source's type, peer review, up to 3 authors, URL, abstract (or "none").
- On the full-text pass it adds an excerpt of at most 12,000 characters, which the graph's `index`
  step prepares: introduction, conclusion and the passages closest to the brief
  (`litsynth.retrieval.excerpts`). If a longer text arrives instead, because the passages could
  not be searched, the agent keeps its first 9,000 and last 3,000 characters.

## Answers

- `parse.py` reads the JSON (code fences allowed), validates it with `ScreeningOutputBatch`, and
  checks there is exactly one decision per label; labels are then mapped back to paper keys.
- An unusable answer gets one repair request showing the problem. A second one fails the run
  with `ScreeningError`. Budget and authentication errors are not retried.

## Cost

One call per batch: about 20 abstracts, or 3 full-text excerpts (around 10k input tokens).
Every call counts towards the run's cost cap.

## Tests

- Unit: `tests/unit/agents/test_llm_screen.py` (fake chat model), and
  `tests/unit/graph/test_pipeline.py` (the real agent in the graph with scripted answers).
- Integration: `tests/integration/test_llm_screen.py` (your LLM endpoint, run locally).
