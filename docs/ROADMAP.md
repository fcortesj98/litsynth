# Roadmap

litsynth is built incrementally: one small, tested, reviewed pull request at a time. We get a thin
end-to-end path working early, then replace stubs with real implementations.

**Status:** ⬜ planned · 🚧 in progress · ✅ done

Each step is one or more PRs. A step that turns out larger than planned is split. After each merge,
the status and PR links here are updated.

| Phase | Step | Description | Status | PR(s) |
|---|---|---|---|---|
| 0 | Foundation | `uv` project with src layout, ruff, mypy, pytest (markers `integration`, `eval`), pre-commit, `.env.example`, GitHub Actions CI (lint, type check, unit and contract tests, coverage gate), PR and issue templates, `ROADMAP.md`, `ARCHITECTURE.md`, ADR 0001. | ✅ | [#1](https://github.com/fcortesj98/litsynth/pull/1) |
| 1 | Core domain | Pydantic models (`Paper` with DOI/OpenAlex/S2/arXiv IDs, `Evidence`, `Report`), ID normalization, deduplication, settings, and a SQLite paper registry that tracks which papers have been seen. Split into 1a (models, IDs), 1b (dedupe, settings), 1c (registry). | ✅ | [#3](https://github.com/fcortesj98/litsynth/pull/3), [#4](https://github.com/fcortesj98/litsynth/pull/4), [#5](https://github.com/fcortesj98/litsynth/pull/5) |
| 2 | Agent framework | Base `Agent` protocol with typed I/O; agent registry (config + entry points); LLM factory with per-agent model config supporting any OpenAI-compatible endpoint and local open-weight models via Ollama; token/cost tracking with a per-run budget cap; test harness using fake chat models. Split into 2a (agent contract, registry), 2b (LLM factory), 2c (usage, budget cap). | ✅ | [#6](https://github.com/fcortesj98/litsynth/pull/6), [#7](https://github.com/fcortesj98/litsynth/pull/7), [#8](https://github.com/fcortesj98/litsynth/pull/8) |
| 3 | Walking skeleton | LangGraph graph wiring stub agents end to end (search → dedupe → pre-filter → screen on abstracts → retrieve → screen on full text → extract → synthesize → verify), a CLI command that runs it, and an end-to-end test with fakes. Includes the stage contracts and the deterministic rules of the 0–5 [screening method](screening-method.md). Split into 3a (stage contracts, screening rules), 3b (stub agents, pipeline config), 3c (graph), 3d (CLI). | ✅ | [#9](https://github.com/fcortesj98/litsynth/pull/9), [#10](https://github.com/fcortesj98/litsynth/pull/10), [#11](https://github.com/fcortesj98/litsynth/pull/11), [#12](https://github.com/fcortesj98/litsynth/pull/12) |
| 4 | Source layer | Sources are configuration: each source is a search tool of an MCP server declared in YAML (paper-search-mcp for OpenAlex, Crossref, arXiv, Semantic Scholar and HAL; pubmed-search-mcp for PubMed and Europe PMC; Google Scholar through SerpApi), loaded through `MultiServerMCPClient`, with one generic parser, a built-in Sci-Hub/scraping deny-list, rate limiting, retries and recorded fixtures ([ADR 0009](adr/0009-source-layer.md), [ADR 0010](adr/0010-mcp-first-sources.md)); a no-LLM `basic_search` agent that searches all sources at once and degrades gracefully when some fail. Split into 4a (interface, HTTP foundation), 4b (MCP source config, deny-list, generic parser), 4c (MCP client and server pool), 4d (more servers: PubMed/Europe PMC, Google Scholar through SerpApi), 4e (`basic_search`). | ✅ | [#13](https://github.com/fcortesj98/litsynth/pull/13), [#15](https://github.com/fcortesj98/litsynth/pull/15), [#17](https://github.com/fcortesj98/litsynth/pull/17) (reviewed as [#16](https://github.com/fcortesj98/litsynth/pull/16)), [#18](https://github.com/fcortesj98/litsynth/pull/18), [#19](https://github.com/fcortesj98/litsynth/pull/19) |
| 5 | Full-text retrieval | Full-text routes are configuration: tools of the MCP servers already used for search (PubMed Central/Europe PMC, arXiv, Unpaywall and CORE, Semantic Scholar open-access PDFs), tried in order per paper and reported by name ([ADR 0011](adr/0011-fulltext-routes.md)); a no-LLM retrieve agent; a small custom FastMCP server for publisher TDM APIs (Wiley, Elsevier, Springer Nature), each enabled only if its key is set, routed by DOI prefix. Split into 5a (route config and runner), 5b (retrieve agent), 5c (publisher TDM server, [ADR 0012](adr/0012-publisher-tdm-server.md)). | ✅ | [#20](https://github.com/fcortesj98/litsynth/pull/20), [#24](https://github.com/fcortesj98/litsynth/pull/24), [#25](https://github.com/fcortesj98/litsynth/pull/25) |
| 6 | Search agent | Query generation and expansion from a research question, multi-source search, merging, and a separate web-research agent (Tavily and Google web through SerpApi). Both agents make one LLM call to write queries, then search in plain Python. Split into 6a (shared search runner, per-source query limits, several agents in the search stage, queries in the report), 6b (`llm_search`), 6c (`web_research`), see [ADR 0013](adr/0013-search-agents.md). | 🚧 | [#26](https://github.com/fcortesj98/litsynth/pull/26), [#27](https://github.com/fcortesj98/litsynth/pull/27), 6c in review |
| 7 | Screening and evaluation agent | LLM screening agent implementing the 0–5 [screening method](screening-method.md) (score, source type, subjects, evidence conditions, reason) on both passes, on top of the plain-Python pre-filter and rules from Phase 3. | ⬜ | |
| 8 | Retrieval and parsing | PDF/XML parsing (GROBID or Docling behind an interface), chunking, and a vector store. | ⬜ | |
| 9 | Extraction and summarization agent | Structured evidence fields with source locations, plus per-paper summaries. | ⬜ | |
| 10 | Synthesis and verification agents | A report built from the evidence table, then claim-by-claim citation checking. | ⬜ | |
| 11 | Orchestration hardening | Checkpointing and resume, a human approval step after screening, error handling, observability (LangSmith or Langfuse). | ⬜ | |
| 12 | Monitoring and output | Scheduled runs that process only new papers; Markdown/BibTeX export with optional PDF/docx. | ⬜ | |
| 13 | Evals | Golden datasets and metrics for screening, extraction accuracy and citation faithfulness, plus a report on eval results. | ⬜ | |

## Process

1. Each step starts with a design proposal (files, interfaces, tests) that is approved before code is written.
2. The step is implemented on a feature branch (`feat/…`, `fix/…`, `chore/…`) with tests in the same PR.
3. The full check command passes locally and in CI before review.
4. After merge, this file is updated and the next step begins on a new branch.
