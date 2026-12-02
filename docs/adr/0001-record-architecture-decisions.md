# 0001. Record architecture decisions

- **Status:** accepted
- **Date:** 2026-12-02

## Context

litsynth is built incrementally over many small pull requests. Choices about schemas, interfaces
and dependencies are made along the way, and the reasons behind them are easy to lose once the PR
is merged. Contributors (human or AI) starting a new step need to know why things are the way they
are, without reading every past PR discussion.

## Decision

We record architecturally significant or non-obvious decisions as Architecture Decision Records
(ADRs), following Michael Nygard's format (Context, Decision, Consequences).

- ADRs live in `docs/adr/` as `NNNN-short-title.md`, numbered sequentially, starting from
  [`0000-template.md`](0000-template.md).
- An ADR is added in the same PR as the change it describes.
- Accepted ADRs are not rewritten. A changed decision gets a new ADR that supersedes the old one,
  and the old one's status is updated to point to it.

## Consequences

- The reasoning behind decisions stays in the repository, next to the code.
- Writing an ADR adds a small cost to PRs that make significant decisions; trivial choices do not
  need one.
- `docs/ARCHITECTURE.md` describes the current design; ADRs explain how it got there.
