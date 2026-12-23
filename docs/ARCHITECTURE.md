# Architecture

This document describes the target architecture of litsynth. Each section says whether it is
**current** (exists in the code) or **planned** (and in which roadmap phase it arrives). It is kept
in step with the code: a PR that changes the architecture updates this file. Individual decisions
are recorded as ADRs in [`adr/`](adr/).

## 1. Purpose, goals and non-goals

litsynth answers a research question by searching scholarly and web sources, screening and
evaluating papers, retrieving full text where it is legally available, extracting structured
evidence, and writing a cited synthesis whose every claim is checked against its source. It can
re-run on a schedule and report only what is new.

**Goals**

- Traceability: every statement in a report points to a source passage that supports it.
- Pluggability: new agents are added as packages and registered, without editing the core graph.
- Provider independence: any OpenAI-compatible LLM endpoint or local open-weight models, chosen by configuration.
- Cost control: token and cost tracking per agent and per run, with a hard per-run budget cap.
- Testability: every component runs in tests without network access or a real LLM.

**Non-goals**

- Obtaining full text through unauthorized routes (e.g. Sci-Hub). These are always disabled.
- Replacing a reference manager. litsynth can read a local Zotero library but does not manage one.

## 2. Pipeline overview — *current: real search, screening and retrieval agents; later stages stubbed*

```mermaid
flowchart LR
    Q[Research brief] --> S[Search]
    S --> D[Deduplicate]
    D --> RC[Recall<br/>earlier runs]
    RC --> P[Pre-filter<br/>metadata]
    P --> EN[Look up missing<br/>abstracts]
    EN --> SA[Screen<br/>abstracts]
    SA --> A{Human approval<br/>optional}
    A --> R[Retrieve full text<br/>shortlist only]
    R --> IX[Index passages<br/>pick excerpts]
    IX --> SF[Screen<br/>full text]
    SF --> E[Extract and summarize]
    E --> SY[Synthesize]
    SY --> V[Verify citations]
    V --> OUT[Report + BibTeX]
    M[Monitor: scheduled re-run] -.-> S
    REG[(Paper registry)] <-.-> RC
    REG <-.-> M
```

Each stage has typed input and output models (`litsynth.agents.stages`), and
`config/pipeline.yaml` names the agent that runs it ([ADR 0007](adr/0007-pipeline-stages.md)).
Deduplication, the pre-filter, batching and screening decisions are plain Python. Screening
follows the 0–5 [screening method](screening-method.md) ([ADR 0008](adr/0008-screening-method.md)):
the model scores, the code derives each paper's status. Full text is fetched only for papers
scored 3 or more. The `llm_screen` agent asks the model, one batch per call, with the same
cached system prompt on both passes ([ADR 0014](adr/0014-llm-screening.md)). The `index` step
indexes the new full texts and picks what the full-text pass reads of each: the introduction, the
conclusion and the passages closest to the brief.

## 3. Package layout — *current (Phases 1–3); later packages planned*

| Package | Responsibility | Phase |
|---|---|---|
| `litsynth.core` | Domain models (`Paper`, `Evidence`, `Report`), settings, logging, errors | 1 |
| `litsynth.agents` | One subpackage per agent, the base `Agent` contract, the registry and the stage contracts | 2, 3 |
| `litsynth.screening` | Screening judgement and decision models, and the deterministic screening rules | 3 |
| `litsynth.graph` | LangGraph state, nodes, wiring and the run entry point (checkpointing in Phase 11) | 3, 11 |
| `litsynth.sources` | `Source` interface, MCP-backed sources and their config, generic result parser, HTTP access | 4 |
| `litsynth.parsing` | Full texts to text with sections and pages: PDF parser interface, tagged text | 8 |
| `litsynth.retrieval` | Full texts to passages, local embeddings, and the fused passage search | 8 |
| `litsynth.mcp_servers` | Custom FastMCP servers (the publisher TDM server, `litsynth-tdm`) | 5 |
| `litsynth.storage` | SQLite paper registry and the vector store interface | 1, 8 |
| `litsynth.output` | Report rendering (Markdown now; BibTeX, PDF and docx in Phase 12) | 3, 12 |
| `litsynth.evals` | Golden sets, the collector of papers to label, and the screening scores | 7 |
| `litsynth.cli` | Command-line entry point: `litsynth run`, `litsynth agents` | 3 |

## 4. Agent contract and plug-in model — *current (Phase 2)*

See [ADR 0004](adr/0004-agent-contract-and-plugins.md).

- Every agent lives in `src/litsynth/agents/<name>/` with its own `README.md`.
- It satisfies the `litsynth.agents.Agent` protocol, usually by subclassing
  `BaseAgent[InputModel, OutputModel]` and implementing `async run()`. Input is validated and
  the output type checked at the boundary, so agents never exchange untyped dicts.
- It is discovered from the `litsynth.agents` entry point group and enabled or disabled in
  `config/agents.yaml`, so it can be added or removed without editing graph code.
- Its LLM, tools, settings and callbacks are injected through `AgentDeps`, never imported
  globally, so tests can inject fake chat models and fake tools (`litsynth.testing.fakes`).
  `BaseAgent.llm` returns the model with the injected callbacks attached.
- `litsynth.testing.contract.check_agent_contract` verifies the contract. The contract test
  suite runs it on every installed agent, and `litsynth.testing.agents.EchoAgent` is a minimal
  template.
- Deterministic work (deduplication, filtering, DOI routing, scoring arithmetic) is plain Python.
- `config/pipeline.yaml` names the agent for each pipeline stage and holds the screening
  settings (batch sizes, `concurrent_batches`, `max_full_text`, the title rule, extra generic subjects).
  `litsynth.agents.pipeline.check_pipeline` verifies that each agent is enabled and uses its
  stage's contract. Until real agents arrive, deterministic `stub_*` agents
  (`litsynth.agents.stubs`) serve every stage.

## 5. Graph state and data flow — *current (Phase 3); checkpointing planned (Phase 11)*

`litsynth.graph.run_pipeline(brief, settings=...)` loads `config/`, builds one agent per stage
(with a chat model and a usage handler only for agents that need an LLM), and runs a LangGraph
graph over a typed `RunState`:

| Node | Kind | Writes |
|---|---|---|
| `search` | agent | `candidates` |
| `dedupe` | plain Python | `papers` |
| `recall` | plain Python | `papers` and `decisions` of earlier runs on the same brief, `earlier`, `full_text_tried` |
| `prefilter` | plain Python | `decisions` (rejections by rules) |
| `enrich` | agent, optional | `papers` (missing abstracts filled in), `enrich_notes` |
| `screen_abstract` | agent, in batches | `decisions` (`rejected`, `ambiguous`, `shortlisted`) |
| `retrieve` | agent | `documents` for shortlisted papers not tried before, highest score first, up to `max_full_text` |
| `screen_full` | agent, in batches | `decisions` (`accepted`, `no_pdf`, or downgraded) |
| `extract` | agent | `evidence` (`no_pdf` papers are extracted from their abstract) |
| `synthesize` | agent | `report` |
| `verify` | agent | `report` with verification statuses |

Every node returns only the fields it updates. A `BudgetExceededError` in a node is stored in
`stopped`, keeping what the node finished (for example the screening batches before the cap),
and the run goes straight to the end. A screening coverage error or an authentication error
fails the run. An optional human approval step after screening comes in Phase 11.

## 6. LLM layer — *current (Phase 2); embeddings planned*

See [ADR 0005](adr/0005-llm-backends-and-model-config.md) and
[ADR 0006](adr/0006-cost-tracking-and-budget-cap.md).

- `litsynth.llm.build_chat_model(spec, settings)` is a provider-agnostic factory built on
  `init_chat_model`. The model for each agent is set in `config/models.yaml` (a default plus
  per-agent overrides), never hard-coded.
- Backends, switchable by configuration alone:
  - `openai_compatible`: any OpenAI-compatible endpoint, configured through `LLM_BASE_URL`,
    `LLM_API_KEY`, `LLM_MODEL` and the required `LLM_PRICE_INPUT_PER_MTOK` /
    `LLM_PRICE_OUTPUT_PER_MTOK`;
  - `ollama`: local open-weight models served by Ollama, priced at zero, for high-volume steps,
    offline work, or when the hosted budget is exhausted.
- Embeddings use a local open-weight model (sentence-transformers or Ollama). *Planned for Phase 8.*
- Per-token prices are configuration. A `UsageTracker` per run records token usage and cost per
  agent through a callback injected into each agent (`tracker.handler(agent, pricing)`). Before
  each call to a priced model it checks the per-run cap (`LITSYNTH_RUN_COST_CAP_USD`) and refuses
  with `BudgetExceededError` once the cap is spent, so the run stops cleanly with a clear
  message. Local Ollama models are never refused.
- System prompts are stable and placed first in each request (`litsynth.llm.build_messages`) so
  provider prompt caching works.
- Authentication errors (HTTP 401/403, i.e. an expired or revoked key) surface as
  `LLMAuthenticationError`, with a message telling the user to check or renew `LLM_API_KEY`.

## 7. Source layer — *in progress (Phase 4)*

See [ADR 0009](adr/0009-source-layer.md) and [ADR 0010](adr/0010-mcp-first-sources.md).

- Every source implements the `Source` protocol (`name`, `async search(SourceQuery) -> list[Paper]`)
  and raises `SourceError` when it cannot answer, so a run can continue with the other sources.
- Sources are configuration: each entry in `config/sources.yaml` is one search tool of an MCP
  server, with argument templates and an optional field mapping. Adding a source or a server is
  YAML only. Shipped: paper-search-mcp (OpenAlex, Crossref, arXiv, Semantic Scholar, HAL,
  Europe PMC), pubmed-search-mcp (PubMed) and, when `SERPAPI_API_KEY` is set, Google Scholar
  through SerpApi's hosted server (streamable HTTP).
- `McpSourcePool` starts each needed server once through `MultiServerMCPClient`, checks the tools
  exist, and builds one `McpSource` per source; a server that fails only fails its own sources.
  One generic parser maps any server's records to `Paper`.
- A built-in deny-list refuses Sci-Hub-like tools and scraping tools whatever the config says.
- Servers receive the proxy and `UV_*` variables and the variables mapped in the config (e.g.
  the contact email and optional API keys), from `.env` and the environment; no value is stored
  in the config.
- `litsynth.sources.http` (shared `httpx` client, rate limiter, retries honouring `Retry-After`)
  serves our own HTTP clients, such as the Phase 5 full-text resolver.
- All publisher and API keys are optional; features degrade gracefully (e.g. "abstract only").
- The `basic_search` agent (no LLM) receives a source pool factory through `AgentDeps.sources`,
  builds one query from the brief, and searches every enabled source concurrently. Each source
  has a total time limit per search (`total_timeout_seconds`, retries included); a source that
  fails, times out or crashes is dropped with a note (`RunState.search_notes`, printed by the
  CLI). The search fails (`SearchError`, exit code 6) only if no source could be searched.
- Search agents share `agents/search_runner.py`: several queries on every source, each
  (source, query) pair under the source's time limit. A source runs at most its `max_queries`
  (the first ones; 1 for Google Scholar, which is paid per search), and its `max_results` is
  split across them. The queries run are kept in `RunState.search_queries`, printed by the CLI
  and listed in the report's "Search" section.
- The `llm_search` agent (the default) makes one LLM call that writes up to 4 more keyword
  queries from the brief, answered as JSON and checked in plain Python; the base query and
  a query for reviews always run ([ADR 0013](adr/0013-search-agents.md)).
- The `web_research` agent does the same for grey literature on the `web:` sources (Tavily
  through the `litsynth-web` server, Google web through SerpApi), opened as a separate pool
  kind (`WEB`) so scholarly and web sources never mix. Results are `web_page`s. Any result on
  a shadow library's host is dropped (`is_denied_url`), for every source.
- The `search` stage may list several agents in `config/pipeline.yaml`
  (`search: [a, b]`). They run together as a `SearchGroup`: results are concatenated and
  deduplicated by the next node, one failing agent becomes a note, and the stage fails only if
  every agent fails.

- The `abstract_lookup` agent (no LLM, optional `enrich` stage) looks up missing abstracts by DOI
  before screening, through the `abstracts:` entries of `config/sources.yaml` (OpenAlex), opened as
  the pool kind `ABSTRACTS`. The run says how many papers were screened without an abstract
  (`RunState.enrich_notes`, printed by the CLI; [ADR 0016](adr/0016-abstract-lookup.md)).

## 8. Full-text resolution — *in progress (Phase 5)*

See [ADR 0011](adr/0011-fulltext-routes.md).

- Full-text routes are configuration: the `fulltext:` section of `config/sources.yaml` lists
  tools of the MCP servers already used for search, tried in order for each shortlisted paper:
  PubMed Central by PMCID or PMID, arXiv, open access by DOI (Unpaywall, CORE), Semantic
  Scholar's open-access PDF. A route is tried only if the paper has the identifiers it needs.
- `McpSourcePool(kinds=FULLTEXT)` opens the servers the routes need and builds one `McpRoute`
  per route. Each call has the search sources' safeguards (rate limit, timeout, retries,
  deny-list). An answer shorter than `min_chars`, references not counted, is no full text.
- Downloaded PDFs stay under `LITSYNTH_DATA_DIR/fulltext`. litsynth reads them itself (`pdf_file`).
- `litsynth.parsing` turns PDFs and tagged text into a `ParsedText`: the text with its sections
  (title, kind, level) and pages as exact positions, which each `Document` keeps
  ([ADR 0019](adr/0019-structured-full-text.md)). PDFs are read behind the `PdfParser` interface.
- The `mcp_retrieve` agent (no LLM) tries the routes in order for each shortlisted paper, 4
  papers at a time, each under a total time limit; the first route with text wins and is
  recorded on the document. A paper no route can serve keeps its abstract, with a note
  (`RunState.retrieve_notes`, printed by the CLI with a count of full texts per route).
- Publisher TDM routes (Wiley, Elsevier, Springer Nature) go through litsynth's own FastMCP
  server, `litsynth-tdm`, one process per publisher, started only when its key is set and routed
  by DOI prefix ([ADR 0012](adr/0012-publisher-tdm-server.md)).

## 9. Storage — *current*

- **Paper registry** (`litsynth.storage.registry.PaperRegistry`, SQLite): every paper seen across
  runs, with a durable `paper_id`, its canonical identifiers, merged metadata, and the run that
  first saw it. It matches incoming papers by identifier or by the title rule of
  [ADR 0002](adr/0002-paper-identity-and-deduplication.md) and
  [ADR 0017](adr/0017-web-results-and-preprints.md), and drives "new since last run".
  See [ADR 0003](adr/0003-paper-registry-storage.md).
- **Memory of earlier runs** (`litsynth.storage.memory.BriefMemory`): the registry also keeps the
  screening decision of each paper per brief, and the queries each search agent ran. A later run on
  the same brief judges only new papers, still lists the earlier ones, and searches with new queries ([ADR 0018](adr/0018-memory-of-earlier-runs.md)).
- **Full texts** are kept in the registry with their sections, pages, route and date, one per paper
  for all briefs, so none is downloaded twice. `litsynth texts` lists and deletes them
  ([ADR 0020](adr/0020-saved-full-texts.md)).
- **Passage index** (`litsynth.storage.passages.PassageStore`, LanceDB in `data/passages`): the full
  texts split into passages, with a vector and metadata for each. It is built from the registry
  and follows it: `PassageIndex.sync` adds new texts and removes deleted ones
  ([ADR 0021](adr/0021-passage-search.md)).
- **Passage search** (`litsynth.retrieval`): three rankings, by meaning (vectors from a local
  sentence-transformers model), keywords and metadata, combined with reciprocal rank fusion.
  `litsynth find "..."` uses it. No LLM, no hosted service. Settings are in `config/retrieval.yaml`.

## 10. Configuration and secrets — *current*

- Settings are loaded with `pydantic-settings` from environment variables and `.env`.
- `.env.example` lists every variable with generic placeholders.
- The research brief (question, subject, domain, period, criteria) is configuration too:
  `litsynth run` reads `config/brief.yaml`, or the file given with `--brief`
  (`litsynth.core.brief`). It is git-ignored; `config/brief.example.yaml` is the template. A
  question on the command line ignores the file, so fields of another topic never leak in.
- This is a public repository: secrets, internal hostnames, organization names and budgets live
  only in `.env` and other git-ignored local files.

## 11. Testing strategy — *current*

| Layer | Marker | Network / LLM | Runs in CI |
|---|---|---|---|
| Unit (`tests/unit`) | none | No: respx, fake chat models, in-memory MCP clients | Yes |
| Contract (`tests/contract`) | none | No | Yes |
| Integration (`tests/integration`) | `integration` | Yes; skipped when keys or services are missing | No |
| Evals (`tests/evals`) | `eval` | Yes; small golden datasets | No |

Coverage on `src/` must stay at or above 85% (enforced in CI). Recorded fixtures live in
`tests/fixtures/`.

Screening quality is measured on golden sets: a brief plus papers labelled by a person, on any
topic (`litsynth.evals`, [how to](../tests/evals/README.md)). The eval sends them through the
pipeline's own pre-filter and abstract pass and reports precision, recall and disagreements.
Sets are private by default (`data/golden/`).

## 12. Extension points and open questions

**Extension points**: new agents (registry), new sources (MCP YAML or a direct client), new
full-text routes (resolver), new output formats (exporters), other PDF parsers
(`PdfParser`), new vector store backends.

**Open questions** (to be settled by ADRs when the phase starts):

- Vector store backend.
- Observability: LangSmith vs Langfuse.
