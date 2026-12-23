# 0015. Finding search errors that a server hides

- **Status:** accepted; amends "Failure handling in a search" in [0010](0010-mcp-first-sources.md)
- **Date:** 2026-12-23

## Context

paper-search-mcp answers many failed searches with an empty, successful result and only logs the
error. When OpenAlex answered HTTP 429 to every search, the run said `openalex: no results`: no
retry, and a review that looked complete without its largest source. For the pinned commit (the
latest one when this was written):

| Source | When the API fails | Handling |
|---|---|---|
| openalex, hal | empty list, error on stderr | found in stderr |
| crossref | one retry on 429, then empty list, error on stderr | found in stderr |
| semantic_scholar | tool error; unexpected failures give an empty list and a line on stderr | tool error, or found in stderr |
| arxiv | tool error for 429 and 406; empty list and **no trace** for lasting 5xx, other statuses and network errors | the note on an empty answer says so |
| europe_pmc | empty list, error on stderr | found in stderr |
| pubmed (pubmed-search-mcp) | tool error | already reported |

The server sends no MCP log messages, so stderr is the only signal.

## Decision

- **Read the server's stderr.** A source may set `error_log`, a regex for the lines that mean its
  search failed. Its server's stderr then goes to a temporary file. When a call returns no records,
  the lines added since it started are searched; a match becomes a tool error, so the existing
  retries, backoff and notes apply. Answers with records are never checked.
- **Say so when there is no signal.** `hides_errors: true` makes the note "no results (the server
  may hide errors)".
- **No fork or patch of the server.** Upstream is working on Crossref
  ([#163](https://github.com/openags/paper-search-mcp/issues/163)); once a source raises its
  errors, its setting can be removed.

## Consequences

- Log lines do not name the call they belong to. If two queries to one source overlap and one
  fails, an empty answer to the other is retried or reported as failed too. That errs towards
  showing a problem.
- The patterns follow the server's wording: check them when changing the pinned commit. If they go
  stale, failures are hidden again.
- The server's log no longer prints to the terminal. It goes to litsynth's logger: DEBUG, or
  WARNING for the last lines when the server cannot start.
- `COLUMNS` is set for the server because its log handler otherwise wraps at 80 columns.
