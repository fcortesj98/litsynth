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
