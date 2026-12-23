# litsynth

A multi-agent system for automated literature research.

litsynth searches scholarly databases and the web, evaluates the papers it finds, and writes a cited summary of what is known about a topic, and what is new since the last run.

## How it works

Specialized agents work together, each with one job:

- **Search**: queries open sources (OpenAlex, Semantic Scholar, arXiv, PubMed, …) through MCP servers
- **Screen**: ranks papers by relevance and credibility
- **Summarize**: extracts key findings from each paper
- **Synthesize**: writes a report, with every claim checked against its source

New agents can be plugged in without changing the core.

## Built with

Python · LangGraph · MCP · works with any OpenAI-compatible LLM or local open-weight models

## Status

🚧 Early development: built step by step through reviewed, tested pull requests.
See the [roadmap](docs/ROADMAP.md) and the [architecture](docs/ARCHITECTURE.md).

## Usage

Search, screening and full-text retrieval use real sources and your LLM. Extraction, synthesis
and verification are still placeholders; real agents replace them phase by phase.

Describe your topic once in a brief file, then run it:

```bash
uv sync
cp config/brief.example.yaml config/brief.yaml   # then edit it: question, subject, domain, since
uv run litsynth run --out report.md
uv run litsynth agents           # enabled agents and the agent for each pipeline stage
uv run litsynth texts            # full texts saved by earlier runs; --delete removes them
uv run litsynth find "how to detect bearing faults"   # passages in the saved full texts
```

| Command | Brief used |
|---|---|
| `litsynth run` | `config/brief.yaml` |
| `litsynth run --brief other.yaml` | `other.yaml`, e.g. one file per topic |
| `litsynth run "A question" --subject ... --domain ...` | the question and options only; `brief.yaml` is not read |

With a brief file, `--subject`, `--domain`, `--since`, `-i` (include) and `-x` (exclude) replace
its fields for one run. `config/brief.yaml` is git-ignored, so your topic stays private.

Runs on the same brief add up: each one searches with new queries, papers already judged keep their
decision, and the report lists the new papers first, then those of earlier runs. All this is saved
in `data/registry.sqlite3`. If any field of the brief changes, the next run starts from zero. Use
`--fresh` to judge papers again for the same brief, for example after changing the screening model.

Full texts are saved there too, so no run downloads one twice. Check that your publisher agreements
allow local copies. `litsynth texts` shows what each route saved, and
`litsynth texts --route elsevier_tdm --delete` deletes the texts of one route.

`litsynth find` searches the saved texts by meaning, keywords and metadata, and prints the best
passages with their paper, section and page. `--paper`, `--since` and `--kind` (e.g. `methods`)
narrow it down. It runs on your computer without an LLM. The first search downloads the embedding
model of `config/retrieval.yaml` (about 130 MB) and indexes the texts, which takes a few seconds
per paper.

The Markdown report goes to stdout or `--out`. The screening summary and the LLM usage table
go to stderr. `--cost-cap` overrides `LITSYNTH_RUN_COST_CAP_USD` for one run.

| Exit code | Meaning |
|---|---|
| 0 | Completed |
| 2 | Configuration error (`config/`, `.env` or options) |
| 3 | Stopped by the cost cap; the partial report is still written |
| 4 | The LLM endpoint rejected the API key |
| 5 | Screening failed: the model's answers for a batch could not be used |
| 6 | No source could be searched |

Configuration lives in `config/`: `brief.yaml` (your topic), `agents.yaml` (enabled agents),
`pipeline.yaml` (agent per stage, screening settings), `models.yaml` (model per agent) and
`sources.yaml` (search sources and full-text routes). See the
[screening method](docs/screening-method.md).

## Development

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 if needed.

```bash
uv sync                          # create .venv with dev dependencies
cp .env.example .env             # then fill in the values you need
uv run pre-commit install        # run lint, format, type and secret checks on each commit
```

Checks (the same ones CI runs):

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest -m "not integration and not eval" --cov
```

Integration tests and evals call real APIs or models and run only locally, when the required keys
are set: `uv run pytest -m integration`, `uv run pytest -m eval`.

## License

[MIT](LICENSE)
