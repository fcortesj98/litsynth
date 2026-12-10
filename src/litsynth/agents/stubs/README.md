# Stub agents

Deterministic placeholders for every pipeline stage, so the walking skeleton runs end to end
with no network, no LLM and no API keys. `config/pipeline.yaml` selects them for every stage
not yet replaced by a real agent; each phase replaces one by changing one line there.

They are scaffolding, so they share one package instead of one subpackage each. Real agents
get their own subpackage and README (see `CLAUDE.md`).

| Agent | Stage | Behaviour | Replaced in |
|---|---|---|---|
| `stub_search` | search | Returns the fictional sample papers in `data.py` (reserved `10.5555` DOIs), whatever the brief; still usable offline | Phase 4 (`basic_search`) |
| `stub_screen` | screen | Scores 3 if a paper has an abstract or text, otherwise 2; every condition `yes`; subject from the brief | Phase 7 |
| `stub_retrieve` | retrieve | Uses the abstract as `abstract_only` text; closed-access papers or papers without an abstract are `unavailable`; still usable offline | Phase 5 (`mcp_retrieve`) |
| `stub_extract` | extract | One evidence record per document with text, summarized by its first sentence | Phase 9 |
| `stub_synthesize` | synthesize | One "Findings" section with one claim per evidence record | Phase 10 |
| `stub_verify` | verify | Returns the report unchanged; claims stay `unverified` | Phase 10 |

The sample papers exercise every path of the skeleton:

- a published paper and its preprint, which deduplication merges;
- a 2005 paper, rejected by the pre-filter when `since` is 2006 or later;
- a paper without an abstract, which screening leaves `ambiguous`;
- a closed-access paper, which has no text and ends up `no_pdf`.

All are registered under the `litsynth.agents` entry point group in `pyproject.toml`.
