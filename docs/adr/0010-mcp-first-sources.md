# 0010. MCP-first sources

- **Status:** accepted; supersedes the direct-client part of [0009](0009-source-layer.md);
  empty answers are amended by [0015](0015-hidden-source-errors.md)
- **Date:** 2026-12-04

## Context

ADR 0009 planned one hand-written client and parser per scholarly API. Maintained MCP servers
already wrap these APIs (OpenAlex, Crossref, arXiv, Semantic Scholar, HAL and many more), so
writing our own clients repeats their work and makes every new source a code change.

## Decision

- **Sources are configuration.** Each source in `config/sources.yaml` is one search tool of one
  MCP server, with argument templates (`{text}`, `{limit}`, `{since}`, `{since_year}`; an
  argument that needs a date is left out when the run has none), an optional `id_type` for the
  record's ID, and an optional field mapping. Adding a source, or a server, is a YAML entry.
- **One generic client and parser.** `McpSourcePool` starts each needed server once (stdio,
  through `langchain-mcp-adapters`), checks that each configured tool exists, and builds an
  `McpSource` per source. The parser reads structured or text tool results, finds the record
  list, and maps each record to `Paper` through dotted, `|`-separated paths, decoding strings
  that hold JSON or Python literals.
- **First server:** [paper-search-mcp](https://github.com/openags/paper-search-mcp) (MIT), run
  with `uvx`, pinned to a commit (release 0.1.4 has a broken HAL tool) and to `mcp<2` (it is
  written for the MCP SDK 1.x). It stays outside our process and our lockfile.
- **More servers, same mechanism.** A server is either a subprocess (`stdio`) or a remote
  endpoint (`streamable_http`, with headers that may use `${VAR}` from `.env`). A server with
  `enabled_if_env` is skipped quietly until those variables are set. A source can name where its
  record list sits (`results_path`) and the most results its tool accepts (`max_limit`).
  Shipped:
  - [pubmed-search-mcp](https://github.com/u9401066/pubmed-search-mcp) (Apache-2.0, `uvx`,
    pinned) for PubMed, through its `unified_search` tool with JSON output and full records
    (the default ones cut abstracts to 400 characters). Europe PMC is searched through
    paper-search-mcp, because `unified_search` returns no abstract for it. Both are biomedical,
    so they add little to engineering questions; disable them in YAML if so.
  - Google Scholar through SerpApi's official hosted MCP server, used only when
    `SERPAPI_API_KEY` is set. The key goes in an `Authorization` header, never in the URL.
    SerpApi bills per successful search (the free plan has a monthly allowance), and one run
    makes one Scholar search.
- **Safety.** A built-in deny-list refuses tools that reach unauthorized copies of papers
  (Sci-Hub, LibGen, Anna's Archive, Z-Library, and `download_with_fallback`, which has a
  Sci-Hub option) or scrape sites whose terms forbid it (`search_google_scholar`; Google Scholar is reached only through SerpApi's licensed API). It is applied
  when the config loads and cannot be turned off there. Only tools named in the config are
  ever called.
- **Environment.** Servers get MCP's minimal default environment plus the proxy variables, the
  `UV_*` variables (so `uvx` uses the same package index), and the variables mapped in `env`
  (server name to *our* variable name, read from `.env` and the environment). No value is ever
  written in the config.
- **Failures.** A tool error, a timeout (retried with backoff up to `max_retries`) or a server
  that fails to start becomes a `SourceError` for the affected sources only.
- **Failure handling in a search (4e).** The search agent runs every source in its own task
  under `total_timeout_seconds` (default 90 s, retries included), so one slow source never holds
  up a run for long. Any failure of one source, including a server that crashes mid-search, drops
  only that source and adds a note to the run; the search fails only when no source could be
  searched. A source that answers with no results counts as searched, and empty answers are not
  retried by themselves: that would waste calls (and paid SerpApi searches). Servers that return
  an empty list when a search fails are handled in [ADR 0015](0015-hidden-source-errors.md).

## Consequences

- Breadth comes from configuration, and API changes are the server's maintainers' job.
- Metadata is thinner than direct clients would give: paper-search-mcp returns no retraction,
  peer-review or (for most sources) publication-type fields. The prefilter then relies on the
  period and title rules, and the LLM screener judges the type. Enrichment by DOI can be added
  later as another tool call.
- We depend on third-party servers: versions are pinned, outputs are recorded as fixtures, and
  the integration test checks them locally.
- Starting a server takes a few seconds per run, and `uvx` needs network access to install it
  the first time (and git for a commit pin).
- `litsynth.sources.http` (rate limiting and retries over HTTP) stays for our own servers and
  the full-text resolver (Phase 5).
