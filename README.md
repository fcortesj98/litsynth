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

## License

TBD
