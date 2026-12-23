# 0013. Search agents

- **Status:** accepted
- **Date:** 2026-12-15

## Context

`basic_search` sends one query (the subject plus the domain) to every source. One wording misses
papers that describe the same idea in other words ("condition monitoring" for "predictive
maintenance", "RAG" for "retrieval-augmented generation"). Phase 6 adds query generation and,
separately, web research for grey literature.

## Decision

- **One LLM call writes the queries; searching stays plain Python.** No tool-using loop: cost
  and behaviour are predictable, and screening (Phase 7) still decides relevance.
- **JSON in the prompt, not tool calls.** The model answers `{"queries": [...]}`, read by
  Pydantic after stripping code fences. This works the same on any OpenAI-compatible endpoint,
  on Ollama and with fake chat models in unit tests.
- **The base query always comes first** (on the first run for a brief). The generated queries are added to `basic_search`'s
  query, never replace it, so a generated search never covers less. Sources limited to one
  query use it.
- **Checks in plain Python:** normalized whitespace, no empty, duplicate or over-long queries,
  at most 4 used. An unreadable answer falls back to the built-in queries with a note. Errors of
  the model call itself (budget, authentication, endpoint down) are not swallowed.
- **A review query always runs in `llm_search`** (added 2026-12-23): the subject plus "review",
  written in plain Python and placed second. A model asked for "relevant papers" rarely looks
  for reviews, which are often the best way into a topic. It leaves out the domain to reach
  reviews from neighbouring fields; screening rejects those that don't fit.
- **Later runs on the same brief use other queries** (added 2026-12-23). The model sees the queries
  its agent already ran ([ADR 0018](0018-memory-of-earlier-runs.md)) and is asked for different
  ones; exact repeats are dropped in code. The new queries then come first, so sources limited to
  a few queries spend them on new wording instead of repeating the base query. Free sources still
  run the base and review queries every time, which finds newly published papers.
- **100 results per source by default** (was 50; changed 2026-12-23). Split across 6 queries, 50
  was about 8 results per query, and good papers often ranked lower than that.
- **Cost control per source.** `max_queries` in `config/sources.yaml` limits how many of the
  queries a source runs (1 for paid sources such as Google Scholar through SerpApi), and each
  source's `max_results` is split across its queries, so candidates do not multiply.
- **Several agents in one stage.** `config/pipeline.yaml` may list several search agents; they
  run together as a `SearchGroup`, their results concatenated and deduplicated by the next node.
  One failing agent becomes a note; the stage fails only if all fail.
- **Queries are recorded** in the run state, printed by the CLI and listed in the report, so a
  review can be reproduced.
- **Web research is a separate agent on separate sources.** `web:` in `config/sources.yaml` has
  the same schema as `sources:` but opens only for the `web` pool kind, so web pages never
  enter the scholarly agents' searches. Tavily goes through a small litsynth server
  (`litsynth-web`) because Tavily's own MCP server returns formatted text, not records. Google
  web reuses the SerpApi server, limited to one paid search per run.
- **Shadow-library results are dropped.** Web search can return links to Sci-Hub, LibGen and
  similar mirrors; a host deny-list next to the tool deny-list removes them for every source,
  and configuration cannot turn it off.

## Consequences

- Up to 6 searches per free source per run instead of 1; rate limits and time limits per source
  apply as before.
- Query quality depends on the model; the base query keeps a floor under it.
- `basic_search` remains available, e.g. offline or without an LLM.
- Web results are low-confidence sources: screening decides whether any is worth keeping.
- Tavily's free plan has a monthly allowance; 3 searches per run keep well inside it.
