# 0014. LLM screening

- **Status:** accepted; the full-text excerpt was changed on 2026-12-23 (Phase 8d)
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
- **Full text as an excerpt** of at most 12,000 characters per document, so three documents per
  batch stay around 10k input tokens. A text that fits is given whole, without its references.
  Of a longer one the model reads, in the order of the text, with section titles and gaps marked:
  - up to 3,000 characters of the introduction and 2,000 of the conclusion (or of the beginning
    and end, if there are no such sections);
  - the passages closest to the question, subject and domain of the brief
    ([ADR 0021](0021-passage-search.md)), best first, as long as they fit. The title page and
    abstract are skipped if the abstract is known, since the model gets it separately.
- **An `index` step after `retrieve` makes the excerpts**, and indexes the new texts on the way. The
  agent only receives text, so it needs no access to the index. If the passages cannot be
  searched, the run goes on, and the agent reads the first 9,000 and last 3,000 characters.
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
- The full-text pass sees only part of long papers. What matters but is worded unlike the brief,
  and is in neither the introduction nor the conclusion, can still be missed.
- Until Phase 8d the excerpt was the first 9,000 and last 3,000 characters. The end was often the
  reference list.
- On 16 long texts, each screened twice with both excerpts, the scores moved little more between the
  two excerpts (5.75 of 16 papers on average) than between two runs with the same one (5 with the
  old, 3 with the new). Between repeats, 2 papers changed status with the old excerpt and none with
  the new. This suggests steadier answers, but the sample is too small to show better ones.
- `stub_screen` stays available for offline runs and tests.
- Screening quality is measured by a small golden set and eval (Phase 7c).
