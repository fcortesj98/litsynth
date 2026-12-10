# 0012. Publisher TDM server

- **Status:** accepted
- **Date:** 2026-12-10

## Context

The open-access routes of ADR 0011 rarely find full text for engineering papers: most are
published by Elsevier, Wiley or Springer Nature behind subscriptions. These publishers offer
text-and-data-mining (TDM) APIs to holders of a key, for the articles the key or the
institution is entitled to. No MCP server we use calls them.

## Decision

- **A small custom FastMCP server, `litsynth-tdm`,** in `src/litsynth/mcp_servers/publisher_tdm`,
  with one tool, `fetch_fulltext(doi)`, returning plain text or a short reason it has none.
- **One process per publisher** (`litsynth-tdm wiley|elsevier|springer`), each declared in
  `config/sources.yaml` with `enabled_if_env` on its own key. A missing key is then reported once
  as a skipped route rather than failing on every paper, and each process only receives its
  own key.
- **Routed by DOI prefix** (`doi_prefixes`), after the free open-access routes and before
  Semantic Scholar, so publisher quotas are spent only on papers the free routes could not serve.
- **The server owns retries and rate limits.** It uses the shared `SourceHttp` (backoff,
  `Retry-After`, polite user agent with the contact email) at each publisher's limit: Wiley at
  0.1 requests per second (its terms allow 3 per second but only 60 per 10 minutes), Elsevier
  2, Springer Nature 1. The routes set `max_retries: 0` so retries are not repeated on both sides.
- **Keys go in headers**, except Springer Nature's, which its API takes only as a query
  parameter. Errors never include URLs, and the server replaces any key value found in an
  error message with `***`.
- **Simple text conversion** (`text.py`): pypdf for Wiley's PDFs, the JATS `<body>` for Springer
  Nature, the `ce:sections` of Elsevier's XML. References, figures and tables are left out.
  Elsevier answers an unentitled request with metadata and abstract only; that is reported as
  "not entitled" rather than returned as text.

## Consequences

- Full text for subscription papers depends on the user's keys and institutional network; the
  run notes say which route refused and why.
- Springer Nature's API serves open-access articles only.
- Better parsing (layout-aware PDF extraction) can replace `text.py` later without changing the
  server's tool.
