# `litsynth-web`: web search server

A stdio MCP server with one tool, `tavily_search(query, max_results=10, start_date="")`. It
calls Tavily's search API and returns the results as records (`title`, `url`, `content`,
`published_date`, `score`) that litsynth's generic parser reads. Tavily's own MCP server
returns formatted text instead, which is why this small server exists. Each search asks for
`include_published_date`: Tavily leaves the date out of general searches otherwise, and a
result with no year is capped at `ambiguous` when a run has a `--since` period.

Started only when `TAVILY_API_KEY` is set (`enabled_if_env` in `config/sources.yaml`). The key
goes in a header and is redacted from error messages. Requests are limited to 1 per second,
with the usual retries and backoff (`SourceHttp`).

## Tests

- Unit: `tests/unit/mcp_servers/test_web_search.py` (respx and FastMCP's in-memory client).
