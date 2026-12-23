# `mcp_retrieve` agent

Gets the full text of each shortlisted paper through the full-text routes in
`config/sources.yaml` ([ADR 0011](../../../../docs/adr/0011-fulltext-routes.md)). No LLM.
Selected for the `retrieve` stage in `config/pipeline.yaml`.

| | |
|---|---|
| Input | `RetrieveInput`: the shortlist, highest score first |
| Output | `RetrieveOutput`: one `Document` per paper, plus `notes` on papers without full text and on routes left out |
| Dependencies | `AgentDeps.sources`: a factory that opens the routes (`McpSourcePool` in a real run, fakes in tests) |

## How a paper is served

- The routes are tried in their order in `sources.yaml`. A route is skipped when the paper
  lacks an identifier it needs (e.g. no PMID for `pmc_by_pmid`).
- The first route that returns text wins: `Document(status="full_text", route=<route name>)`.
- The document keeps its sections and pages as positions in the text
  ([ADR 0019](../../../../docs/adr/0019-structured-full-text.md)).
- An answer shorter than the route's `min_chars` counts as no text (tools often answer
  "Error: ..." without flagging an error), and the next route is tried.
- If no route works, the paper is `unavailable` and the note says why for each route tried.
  The pipeline then uses its abstract, as before.

## Limits and failures

- Papers are fetched 4 at a time (`MAX_CONCURRENT_PAPERS`); each route also has its own rate
  limit.
- Each route call has its own total time (`total_timeout_seconds` in `sources.yaml`, 150 s by
  default) and each paper at most `PAPER_TIMEOUT_SECONDS` (180 s) over all routes.
- A route that fails, times out or crashes only moves the paper on to the next route.
- Routes whose server needs a missing key are noted as skipped.
- Downloaded PDFs are kept under `LITSYNTH_DATA_DIR/fulltext`. The graph saves the texts in the
  registry and does not ask this agent for them again
  ([ADR 0020](../../../../docs/adr/0020-saved-full-texts.md)).

## Tests

- Unit: `tests/unit/agents/test_mcp_retrieve.py` (fake routes; no network).
- Integration: `tests/integration/test_mcp_retrieve.py` (real servers, run locally).
