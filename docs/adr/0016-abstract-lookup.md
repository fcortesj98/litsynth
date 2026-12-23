# 0016. Looking up missing abstracts

- **Status:** accepted
- **Date:** 2026-12-23

## Context

Screening reads abstracts, but Crossref rarely has them: in two test searches 41 of 50 papers came
without one. A paper that no other source finds was then judged mostly on its title.

Two services were tried for the same DOIs:

| Service | Result |
|---|---|
| OpenAlex, with an API key | 20 of 41 abstracts, and 17 of 34 in a second test; most of the others are book chapters |
| Semantic Scholar's batch endpoint, with an API key | HTTP 429 on every attempt, so not measured |

## Decision

- **An optional `enrich` stage** between the pre-filter and abstract screening. It gets only papers
  still to be screened that have no abstract. It is optional so that existing pipeline files stay
  valid; `STAGES` marks such stages.
- **Lookups are configuration**, like sources and full-text routes: an `abstracts:` entry in
  `config/sources.yaml` names a tool and its arguments, with `{dois}` for a batch of DOIs.
- **OpenAlex through paper-search-mcp.** Its search tool accepts an empty query with a DOI filter,
  so one call covers 50 papers and no server of our own is needed. It hides errors, so the lookup
  uses `error_log` ([ADR 0015](0015-hidden-source-errors.md)).
- **It never stops a run and never replaces an abstract.** Failures become notes, and the run always
  says how many papers were screened without an abstract, even with the stage left out.

## Consequences

- About half of the missing abstracts are found, on a small sample of two topics. The rest are
  still screened on their title and metadata.
- One more server start per run, and one call per 50 papers. Without `OPENALEX_API_KEY` the call
  shares a daily budget with everyone on the same IP address and may be refused.
- DOIs that contain a comma or `|` would break the filter and are not looked up.
- The pre-filter's title rule runs before the lookup, so it still sees papers without abstracts.
- Another service can be added as a second entry, tried for what the first one misses.
