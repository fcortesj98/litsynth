# 0009. Source layer

- **Status:** accepted; the direct-client part is superseded by [0010](0010-mcp-first-sources.md)
- **Date:** 2026-12-04

## Context

The pipeline needs real papers from open scholarly sources (OpenAlex, Crossref, arXiv, Semantic
Scholar, HAL). The screening rules depend on metadata that generic search tools often drop:
publication type, retraction flag, peer review and open access. Existing MCP servers already
cover many more sources, and adding a source should not require writing a new client. Every
provider has its own rate limits and terms, and the tool must work behind a corporate proxy.

## Decision

- **One interface.** Every source implements the `Source` protocol: a `name` and
  `async search(SourceQuery) -> list[Paper]`. It raises `SourceError(source, detail)` when it
  cannot answer, so callers can carry on with the other sources.
- **Two kinds of source.**
  - *Direct clients* for the core open sources, written by us, mapping each API's metadata
    fully into `Paper`.
  - *Generic MCP sources*: any MCP server declared in `config/sources.yaml` becomes a `Source`
    without code, through `MultiServerMCPClient`, an allow-list of tools, argument mapping and
    a generic result parser. A built-in deny-list of unauthorized full-text tools (Sci-Hub,
    LibGen and similar) always applies and cannot be turned off in configuration. No
    third-party server is enabled by default.
- **Our own MCP server** exposes the direct clients as tools, so other MCP clients and later
  agents can use the same typed search.
- **Shared HTTP access** (`litsynth.sources.http`):
  - one `httpx.AsyncClient` per run, honouring the standard proxy variables, with a user agent
    `litsynth/<version> (<project URL>; mailto:<contact email>)`; the email comes only from
    `LITSYNTH_CONTACT_EMAIL` and is left out when unset;
  - a per-source rate limiter that spaces calls at least `1 / rate_per_second` apart;
  - retries with exponential backoff and jitter on 429, 5xx, timeouts and connection errors,
    honouring `Retry-After` (capped at 60 s), up to `max_retries`; other 4xx fail at once,
    and 401/403 say to check the key in `.env`.
- **Configuration.** `config/sources.yaml` sets, per source, `enabled`, `rate_per_second`,
  `max_retries` and `timeout_seconds`. Defaults respect each provider's documented limits
  (arXiv: one request every 3 seconds). Keys and the contact email stay in `.env`; every key is
  optional.
- **Tests** use respx with recorded, trimmed public responses in `tests/fixtures/sources/`, and
  an injectable clock and sleep so rate limiting and backoff are tested without waiting.

## Consequences

- The screening rules get the metadata they need from the core sources, and new sources can be
  added as configuration.
- Generic MCP sources give poorer metadata than direct clients; the screening rules tolerate
  missing fields.
- The rate limiter is per process: two runs at once could together exceed a provider's limit.
- We maintain five small clients and their fixtures, and must update them when an API changes.
