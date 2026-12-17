# Recorded source responses

Real MCP tool results from the servers in `config/sources.yaml`, trimmed to a few records with
abstracts cut short, used by the unit tests through the `fixture_text` fixture
(`tests/conftest.py`). One folder per server; one file per tool, in the shape of an MCP
`CallToolResult` (`content`, `structuredContent`, `isError`).

When recording a new one:

- Use a generic query and no API key or contact email, so the request holds nothing personal.
- Keep only the records and fields the test needs.
- Check that the file holds no key, email, token or internal host before committing.

`serpapi/documented_google_scholar.json` is not a recording: it is built from SerpApi's
documented Google Scholar response shape with made-up records on `example.org`, because
recording needs a paid API key.
`serpapi/documented_google_web.json` is built the same way from SerpApi's documented Google
web (`organic_results`) shape.

`litsynth_web/tavily_search.json` is a recording of litsynth's own web server
(`src/litsynth/mcp_servers/web_search`) on a generic query, trimmed to three results with the
page text cut short: two with Tavily's `published_date`, one without.

`fulltext/` holds full-text tool results recorded on open-access papers, with the article text
replaced by synthetic paragraphs and session data removed, so no publisher content is
committed. `get_fulltext_doi_no_body.json` is an answer with links but no text.
