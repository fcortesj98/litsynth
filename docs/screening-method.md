# Screening method: 0–5 relevance score

This is the reference for the screening stage. The Phase 7 screening prompt is built from it,
and `litsynth.screening` implements every rule that does not need a model.

**Division of labour.** The model scores batches of documents. It returns a score, a source
type, subjects, the evidence conditions and a reason. It never returns a status or a stage:
plain Python derives them from the score, the conditions, the metadata and the available
text.

## Score bands

| Score | Meaning | Status |
|---|---|---|
| 5 | Central to the subject, or a new, major or contradictory result (or a reference survey) | `accepted` |
| 4 | Notable contribution to the subject | `accepted` |
| 3 | Relevant but marginal for the subject | `accepted` |
| 2 | Undecidable after reading | `ambiguous` |
| 0–1 | Off topic, non-scientific, or outside the period | `rejected` |

A score of 3–5 is `shortlisted` after the abstract pass, and becomes:

- `accepted` once text has been retrieved;
- `no_pdf` when no text is available, or when the `max_full_text` limit was reached. Such
  papers are still extracted, from the abstract, and their evidence is marked `abstract_only`.

The tier records how much weight a paper carries in synthesis: score 3 → `marginal`,
scores 4–5 → `full`.

`ambiguous` is final for the run. The paper is listed for human review and is not re-judged
automatically.

## Evidence conditions

The model answers each condition with `yes`, `no` or `unclear`:

1. `central_subject`: the subject is the main object of the paper (title, abstract or a
   dedicated method), not a mere mention in the related work.
2. `research_document`: a research document (peer-reviewed article, preprint, proceedings,
   thesis) or a laboratory blog, never a product page, technical documentation or press
   release.
3. `verifiable_contribution`: it brings something verifiable (a method, benchmark, dataset,
   case study or synthesis).
4. `domain_match`: the application domain matches the subject. For example, a medical RAG is
   off topic if the subject is industrial maintenance.

A fifth condition, **the period**, is checked in code. The brief's `since` date is a lower
bound: any paper published since then, up to today, is in period.

**Rules applied in code:**

- If any condition is `no` and the score is 2 or more, the paper is `rejected`, because one
  rejection case is enough.
- If `central_subject` is `unclear` and the score is 3 or more, the paper is `ambiguous`.
- If the publication year is unknown and a period is set, a score of 3 or more is capped at
  `ambiguous`, since the period cannot be checked.

Every such change is recorded in the decision's `overrides`, so disagreements between the score
and the conditions stay visible for evals.

## Before the model: the metadata pre-filter

These papers are rejected with a score of 0 and never sent to the model:

- published before the period (`year` earlier than the year of `since`);
- retracted (`is_retracted`);
- an erratum, corrigendum, retraction notice, expression of concern or editorial, detected
  from the title.

## Guidance for each band (for the prompt)

**0–1, rejected.** Reject if at least one of these is true:

- the paper is outside the subject: another domain, or a mere mention without a contribution;
- it is non-scientific or non-verifiable;
- it is outside the period;
- it is an erratum, retraction or editorial.

A title or an abstract is enough to decide.

**2, ambiguous.** Use 2 only if, from the abstract, no acceptance or rejection case clearly
applies:

- the centrality of the subject is undecided (it is mentioned repeatedly, but with no
  identifiable contribution);
- the paper is at the boundary of the application domain;
- the document's status is doubtful (a preprint and its published version look alike);
- the publication date is unknown or inconsistent across sources;
- the abstract is too short and the full text is unavailable.

**3, relevant but marginal.** The paper is clearly within the domain but secondary for the
subject: a close application that is not central, a limited contribution, or an ancillary
dataset or benchmark.

**4, notable contribution.** A substantial and verifiable contribution to the subject (a
method, benchmark, dataset or case study that moves it forward) without being its core.

**5, central contribution.** The subject is the main object of the paper, with a new, central,
foundational or contradictory result, or a reference survey of the domain.

## Source type, confidence and subjects

| `type` | Meaning | Confidence |
|---|---|---|
| `paper` | Peer-reviewed article: journal, conference, survey | high |
| `preprint` | arXiv, HAL, bioRxiv, SSRN | medium |
| `thesis` | PhD or master's thesis | medium |
| `blog` | Laboratory or research team blog | low |
| `other` | Anything else (product page, documentation, press release), always scored 0–1 | low |

- `type` describes the nature of the source, not its quality.
- Metadata wins when it is definitive: `is_peer_reviewed` means `paper`, and a record with only
  an arXiv ID and no venue means `preprint`. The model's own answer is kept as `judged_type`.
- `subjects` is a list of 1 to 4 short keywords (a method, a domain or a dataset), lowercased,
  with no duplicates and no generic words such as "study" or "method". It is never a single
  string.

## Two passes

1. **Abstracts.** Every candidate that passes the pre-filter is scored in fixed batches
   (`abstract_batch_size`), from its title, year and abstract.
2. **Full text.** Text is retrieved for papers scored 3 or more, highest score first, up to
   `max_full_text`. Those papers are scored again from their text in small batches
   (`full_batch_size`), and the score is confirmed or adjusted; the stage becomes `full`.

The model never chooses to read a document and never downloads anything: it only sees what
the pipeline hands it.

## Output format

The model returns one JSON object per batch, with exactly one decision per document:

```json
{"decisions": [{"key": "...", "type": "paper", "subjects": ["..."], "relevance": 4,
  "conditions": {"central_subject": "yes", "research_document": "yes",
                 "verifiable_contribution": "yes", "domain_match": "yes"},
  "reason": "..."}]}
```

- `reason` is one factual English sentence of at most 200 characters, saying what links the
  document to the subject or what sets it apart.
- No other field is allowed: a `status` or `stage` field fails validation.
- If a batch has a missing, unexpected or duplicated key, the run fails with
  `ScreeningCoverageError` rather than accepting a partial batch.
