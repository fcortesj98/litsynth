# `litsynth-tdm`: publisher TDM server

A stdio MCP server for one publisher's text-and-data-mining API
([ADR 0012](../../../../docs/adr/0012-publisher-tdm-server.md)). litsynth starts one process per
publisher whose key is set; see `config/sources.yaml` (servers `*_tdm`, routes `*_tdm`).

```
litsynth-tdm wiley|elsevier|springer
```

Tool: `fetch_fulltext(doi: str) -> str`: the article's text, or a tool error with a short
reason (key not set, access refused, not entitled, not open access, unreadable response).
Section titles are Markdown headings, and text from a PDF has page lines (`--- Page 3 ---`), so
the structure survives in a plain string
([ADR 0019](../../../../docs/adr/0019-structured-full-text.md)).

| Publisher | DOI prefixes | Key in `.env` | Returns | Rate |
|---|---|---|---|---|
| Wiley | 10.1002, 10.1111 | `WILEY_TDM_TOKEN` | PDF, text via pypdf | 0.1/s (60 per 10 min) |
| Elsevier | 10.1016 | `ELSEVIER_API_KEY`, optional `ELSEVIER_INSTTOKEN` | XML, `ce:sections` | 2/s |
| Springer Nature | 10.1007, 10.1038, 10.1186 | `SPRINGER_NATURE_API_KEY` | JATS, `<body>` (open access only) | 1/s |

Full text comes only for articles your key or institution is entitled to. Use it within each
publisher's TDM terms.

## Tests

- Unit: `tests/unit/mcp_servers/test_publisher_tdm.py` (respx and FastMCP's in-memory client;
  synthetic PDFs and XML only).
- Integration: `tests/integration/test_publisher_tdm.py` (the real command; each publisher only
  when its key is set).
