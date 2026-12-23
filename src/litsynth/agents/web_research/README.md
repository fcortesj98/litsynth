# `web_research` agent

One LLM call writes web search queries aimed at grey literature (technical reports, standards,
case studies, theses, white papers, research lab blogs); then the `web:` sources of
`config/sources.yaml` are searched with them, in plain Python. It runs next to `llm_search` in
the `search` stage ([ADR 0013](../../../../docs/adr/0013-search-agents.md)).

| | |
|---|---|
| Input | `SearchInput`: the research brief, `max_results` (per source) and the queries of earlier runs |
| Output | `SearchOutput`: web results as papers, notes, and the queries run |
| Dependencies | `AgentDeps.llm` (model set in `config/models.yaml` under `web_research`, or the default) and `AgentDeps.sources` |

## Queries

Same steps as `llm_search` (`agents/query_plan.py`), with its own system prompt: the base query
first, then the model's queries, checked in plain Python, at most 5 in all. An unreadable answer
falls back to the base query, with a note. On later runs for the same brief, new queries come first,
so the few searches allowed per run are not spent on the base query again.

## Sources

Opened as the `web` pool kind, so scholarly search agents never see web sources and this agent
never sees scholarly ones. Each is used only when its key is set in `.env`:

| Source | Server | Key | Queries per run |
|---|---|---|---|
| `tavily` | `litsynth-web` (Tavily's search API) | `TAVILY_API_KEY` | 3 |
| `google_web` | SerpApi, `engine: google` | `SERPAPI_API_KEY` | 1 (paid per search) |

With neither key set, the agent fails with a note and the scholarly search carries on.

## Results

- Title (without a known site's name, such as "Frontiers |"), URL, the snippet as abstract, and the year when the page gives a date.
- `publication_type` is `web_page` unless the source gives one, so screening treats them as
  low-confidence sources.
- Results on shadow libraries (Sci-Hub, LibGen, Z-Library, Anna's Archive and mirrors) are
  dropped, with a note (`sources/safety.py`, `is_denied_url`).

## Tests

- Unit: `tests/unit/agents/test_web_research.py` (fake chat model and fake sources),
  `tests/unit/mcp_servers/test_web_search.py` (the server, with respx).
- Integration: `tests/integration/test_web_research.py` (Tavily only; skipped without
  `TAVILY_API_KEY` or `LLM_API_KEY`).
