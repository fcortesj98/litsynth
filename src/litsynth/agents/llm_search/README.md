# `llm_search` agent

One LLM call writes search queries from the research brief; then every enabled scholarly source
in `config/sources.yaml` is searched with them, in plain Python. Selected for the `search` stage
in `config/pipeline.yaml` ([ADR 0013](../../../../docs/adr/0013-search-agents.md)).

| | |
|---|---|
| Input | `SearchInput`: the research brief, `max_results` (per source) and the queries of earlier runs |
| Output | `SearchOutput`: the papers, notes on sources that failed, were skipped or found nothing, and the queries run |
| Dependencies | `AgentDeps.llm` (model set in `config/models.yaml` under `llm_search`, or the default) and `AgentDeps.sources` |

## Queries

- The model gets a stable system prompt (`SYSTEM_PROMPT`, cached by providers) and the brief:
  question, subject, domain, inclusion and exclusion criteria, period.
- It answers with JSON, `{"queries": [...]}`: short keyword queries covering synonyms, related
  method names, spelled-out acronyms and the domain's terms. No Boolean syntax, since each
  database reads queries differently.
- `agents/query_plan.py` checks the answer in plain Python:
  - the base query (`build_query`, as in `basic_search`) always comes first;
  - a review query (`review_query`: the subject plus "review", without the domain) comes second,
    whatever the model writes;
  - whitespace is normalized, and empty, duplicate and over-long (150 characters) queries dropped;
  - at most 4 of the model's queries are used, so 6 in all.
- On later runs for the same brief, the prompt also lists the queries already run (the latest 40).
  Repeats are dropped, and the new queries come before the base and review ones.
- An answer that can't be read as a query list, or has nothing new on a later run,
  falls back to the base and review queries, with a note.

## Searching

`run_searches` (`agents/search_runner.py`), as in `basic_search`:
- each source runs its first `max_queries` queries (all by default; 1 for Google Scholar, paid
  per search), and its `max_results` is split across them;
- a failing source only loses its own results, and the search fails only if no source could be
  searched;
- the pool is opened only after the model has answered.

## Cost

- One model call per run: a few hundred input tokens and well under a hundred output tokens.
  It counts towards the run's cost cap like any other call.
- Each source gets up to 6 searches instead of 1. All sources are free except Google Scholar,
  which stays at one SerpApi search per run.

## Tests

- Unit: `tests/unit/agents/test_llm_search.py` and `test_query_plan.py` (fake chat model and
  fake sources).
- Integration: `tests/integration/test_llm_search.py` (your LLM endpoint and the real servers,
  run locally).
