# `abstract_lookup` agent

Finds abstracts for papers that a search returned without one (mostly from Crossref), by DOI,
before screening ([ADR 0016](../../../../docs/adr/0016-abstract-lookup.md)). No LLM. Selected for
the optional `enrich` stage in `config/pipeline.yaml`; remove that line to turn it off.

| | |
|---|---|
| Input | `EnrichInput`: the papers left to screen that have no abstract |
| Output | `EnrichOutput`: abstracts by paper key, plus `notes` on lookups that failed or were left out |
| Dependencies | `AgentDeps.sources`: a factory that opens the lookups (`McpSourcePool` in a real run, fakes in tests) |

## How it works

- The lookups of the `abstracts:` section of `config/sources.yaml` are tried in order, each for
  the DOIs still missing, `batch_size` DOIs per call.
- Papers without a DOI are left as they are. If no paper has one, no server is started.
- A lookup that fails or passes its `total_timeout_seconds` keeps what it found and adds a note;
  the next one is tried. The run always continues.
- The graph only fills in missing abstracts; it never replaces one.

## Tests

- Unit: `tests/unit/agents/test_abstract_lookup.py` (fake lookups; no network).
- Integration: `tests/integration/test_abstract_lookup.py` (real server, run locally).
