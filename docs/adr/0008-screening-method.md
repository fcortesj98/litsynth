# 0008. Screening method

- **Status:** accepted
- **Date:** 2026-12-04

## Context

Screening decides which papers a synthesis rests on, so its decisions must be consistent,
explainable and testable. A boolean include flag with a relevance score and a credibility score
hides why a paper was kept, gives no way to flag undecidable cases, and leaves the model to
decide things that metadata settles more reliably. Screening is also the highest-volume LLM
step, so anything decidable without a model should not cost a call.

## Decision

Adopt the 0–5 relevance method described in [`docs/screening-method.md`](../screening-method.md):

- **The model judges and the code decides.** The model returns a `ScreeningJudgement`: a score
  from 0 to 5, a source type, 1 to 4 subjects, the four evidence conditions answered
  `yes`/`no`/`unclear`, and a reason of at most 200 characters. It is validated with
  `extra="forbid"`, so a model can never set a status or a stage.
- **Code derives the `ScreeningDecision`** (`litsynth.screening.rules`):
  - the status, from the score bands;
  - the consistency overrides: a failed condition rejects, an unclear centrality or an
    unchecked period caps the paper at ambiguous;
  - the source type, where definitive metadata wins over the model;
  - the confidence, from the type;
  - the tier, from the score;
  - the final `accepted` / `no_pdf` status, once retrieval is known.
- **A metadata pre-filter runs before any LLM call, and rejects only near-certain cases**,
  because its mistakes are never reviewed: papers outside the period, retracted papers, and
  non-research publication types reported by the source. A title pattern for errata and
  editorials is only a fallback: it rejects a paper only if the paper also has no
  substantial abstract, and it can be turned off.
- **Strict on the decision, lenient on cosmetics.** Invalid `key`, `type`, `relevance` or
  `conditions` values fail validation. Subjects and an over-long reason are cleaned up instead,
  with each cleanup recorded in the decision's `notes`, so a cosmetic slip never costs a batch.
- **Two passes:** abstracts in large batches, then the full text of the papers scored 3 or more,
  in small batches and up to `max_full_text`.
- **Coverage is strict.** Each batch must return exactly one judgement per submitted key, or the
  run fails with `ScreeningCoverageError`.
- **Ambiguous is final** for the run. Ambiguous papers are listed for human review; the
  approval step comes in Phase 11.

## Consequences

- Every decision carries its evidence: the score, the conditions, the reason and any
  overrides. Evals (Phase 13) can measure where the model and the rules disagree.
- The pre-filter and the full-text cap bound the cost of screening.
- The method's thresholds are code, not configuration, because they define the method. Batch
  sizes and `max_full_text` are configuration (`config/pipeline.yaml`, PR 3b).
- The generic-subject stop-list and the erratum title pattern are heuristics, but neither can
  fail a run, and neither alone can reject a paper that has a real abstract. Their effects
  are recorded (`notes`, `decided_by="rules"`) and can be measured by evals. Sources must fill
  `Paper.publication_type` (Phase 4) for the metadata check to carry most of the load.
