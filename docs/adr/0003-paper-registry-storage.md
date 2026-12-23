# 0003. Paper registry storage

- **Status:** accepted; schema extended by [ADR 0018](0018-memory-of-earlier-runs.md)
- **Date:** 2026-12-03

## Context

litsynth must remember every paper it has seen, across runs, so that scheduled monitoring
(Phase 12) can report only new papers and so a paper keeps one durable identity while it gains
identifiers (an arXiv preprint that later gets a journal DOI). The store is local, single-user,
and small (thousands to tens of thousands of papers). The paper schema will still evolve.

## Decision

- **SQLite via the standard library `sqlite3`**, one file at `Settings.registry_path`
  (`$LITSYNTH_DATA_DIR/registry.sqlite3`), or `:memory:` in tests. It needs no server and no new
  dependency. File databases use WAL mode and foreign keys are enforced.
- **Synchronous API** (`PaperRegistry`). Async graph nodes call it with `asyncio.to_thread`. The
  connection allows use from other threads and a lock serializes access. We do not add
  `aiosqlite`: registry calls are short and few per run.
- **Durable identity is the registry's integer `paper_id`**, not `Paper.key`. The key can change
  when a paper gains a higher-priority identifier.
- **Schema (v1)**:
  - `runs(run_id, started_at, query)`
  - `papers(paper_id, data_json, title_norm, first_seen_at, last_seen_at, first_run_id)`
  - `paper_ids(id_type, id_value → paper_id)`, with `(id_type, id_value)` as the primary key, so
    each identifier belongs to exactly one entry.
- **Paper body as JSON** (`Paper.model_dump_json`). Only what we query on is a column
  (identifiers, normalized title, timestamps, first run). Adding fields to `Paper` with defaults
  needs no migration.
- **Matching follows ADR 0002**: first by any shared identifier, then by the title rule
  (`is_title_match`) among entries with the same normalized title. A match merges the stored and
  incoming records with `merge_papers`, adds new identifiers and updates `last_seen_at`.
- **One transaction per `record()` call**: if anything fails, nothing from that call is stored.
- **Versioning with `PRAGMA user_version`**: migrations are an ordered list applied on open.
  Released migrations are never edited, and a database newer than the code is refused.

## Consequences

- "New since the last run" is a simple query: `new_in_run(run_id)` returns papers whose
  `first_run_id` is that run.
- When an incoming record matches two existing entries (it carries identifiers of both), it
  attaches to the first match, and identifiers owned by the other entry stay there. The registry
  does not merge existing entries. If this happens in practice, a later ADR can add entry merging.
- If the dedupe rules in ADR 0002 change, existing entries are not re-matched automatically.
- JSON bodies are not queryable by field in SQL. That is acceptable for this workload and can be
  revisited with generated columns if needed.
