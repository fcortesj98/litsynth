# 0018. Memory of earlier runs

- **Status:** accepted; adds to the schema of [ADR 0003](0003-paper-registry-storage.md); full texts
  are now saved too ([ADR 0020](0020-saved-full-texts.md))
- **Date:** 2026-12-23

## Context

Each run started from zero. The model writes other search queries every time, so two runs on the
same brief found different papers: of 139 papers kept by one run, the next one missed 79. Every
run also paid to screen papers that an earlier run had already judged, and since a run reads at
most `max_full_text` full texts, most of the shortlist never had its full text tried.

litsynth is meant to keep adding references on a topic, so a run should build on earlier ones.

## Decision

- **Decisions are saved per paper and brief** in the registry (schema v2):
  `decisions(brief_key, paper_id, first_run_id, decision_json, had_abstract, full_text_tried)`.
- **The queries run are saved per brief and search agent** (schema v3, `queries`), so later runs can
  search with other words ([ADR 0013](0013-search-agents.md)). Only queries that a source really
  ran are saved.
- **A brief is the same only if every field is the same** (`brief_key`, a hash). Another question,
  criterion or start date can change what is relevant, so its papers are judged from the start.
- **A `recall` node after `dedupe`** matches the papers found with the registry, fills in earlier
  decisions, and adds the papers earlier runs kept or left for review. Later nodes only work on
  papers without a decision. `BriefMemory` is injected into the graph, which stays unaware of SQL.
- **A paper is judged again** if its decision was made without an abstract and there is one now,
  or with `litsynth run --fresh`.
- **Full text goes to papers not tried yet**, by score, new papers first at the same score. A
  paper counts as tried once no route had its text, or it was judged on its text.
- **The run is saved at the end, also after a budget stop.** Papers shortlisted by a stopped run
  continue from there, and still count as new because no report listed them.
- **Runs that search or screen with a `stub_*` agent neither read nor save**, so made-up papers
  and scores never reach a real run.
- An unreadable registry stops the run before it spends anything. A failed save only gives a
  warning, so the report is not lost.

## Consequences

- On two saved runs of the same brief, the second judges 254 papers instead of 577, and its report
  lists 167 papers, 31 of them new, instead of 95.
- A wrong rejection stays until `--fresh` or a change of the brief. The same applies after a change
  of the screening model or prompt.
- A full text missed because a service was down is not tried again without `--fresh`.
- Texts are not saved yet (Phase 8): a paper accepted earlier is extracted from its abstract.
- "New in this run" is relative to the brief, not to the registry: a paper seen for another topic is
  still new.
