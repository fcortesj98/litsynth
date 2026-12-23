# `basic_search` agent

Searches every enabled source in `config/sources.yaml` with one query and returns the papers.
No LLM. Selected for the `search` stage in `config/pipeline.yaml`.

| | |
|---|---|
| Input | `SearchInput`: the research brief and `max_results` (per source) |
| Output | `SearchOutput`: the papers, in source order, `notes` about sources that failed, were skipped or found nothing, and the query run |
| Dependencies | `AgentDeps.sources`: a factory that opens a source pool (`McpSourcePool` in a real run, fakes in tests) |

## Query

The brief's subject (or its question when there is no subject), followed by its domain unless
the subject already contains it, e.g. `retrieval-augmented generation industrial maintenance`.
`since` comes from the brief. Each source returns at most `max_results` papers (and at most
its own `max_limit`); deduplication later merges the same paper found by several sources.

## Failures

The searching is `run_searches` in `agents/search_runner.py`, shared with the other search
agents.

- All sources are searched at once, each in its own task.
- Each source has a total time limit per search, retries included
  (`total_timeout_seconds` in `sources.yaml`, 90 s by default).
- A source that fails, times out or crashes (e.g. its server process dies) is dropped from this
  search with a note; the others are unaffected. Sources skipped for a missing key (e.g.
  Google Scholar without `SERPAPI_API_KEY`) are noted too.
- The search fails with `SearchError` only if no source could be searched. A source that
  answers with no results counts as searched. If its server can hide failures, the note says
  "no results (the server may hide errors)"
  ([ADR 0015](../../../../docs/adr/0015-hidden-source-errors.md)).

## Cost

Every run makes one search per enabled source. All sources are free except Google Scholar
through SerpApi, which uses one SerpApi search per run when `SERPAPI_API_KEY` is set. To avoid
that, remove the key or set `enabled: false` on `google_scholar` in `config/sources.yaml`.

## Tests

- Unit: `tests/unit/agents/test_basic_search.py` and `test_search_runner.py` (fake sources
  from `litsynth.testing.sources`; no network).
- Integration: `tests/integration/test_basic_search.py` (real servers, run locally).
