## Summary

<!-- What does this PR change, and why? -->

## Roadmap step

<!-- e.g. Phase 1 – Core domain: Paper model and ID normalization (see docs/ROADMAP.md) -->

## Changes

-

## How it was tested

<!-- Commands you ran and their result. -->

```
uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest -m "not integration and not eval" --cov
```

New or changed tests:

- [ ] Unit
- [ ] Contract
- [ ] Integration (`@pytest.mark.integration`, run locally only)
- [ ] Eval (`@pytest.mark.eval`, run locally only)

## Checklist

- [ ] ruff, ruff format, mypy and pytest pass locally
- [ ] Coverage on `src/` is at least 85%
- [ ] Tests ship in this PR alongside the code
- [ ] `.env.example` updated for any new variable (generic placeholders only)
- [ ] ADR added in `docs/adr/` for any non-obvious design decision
- [ ] `docs/ROADMAP.md` updated if relevant
- [ ] No secrets, internal hostnames or URLs, organization names, budgets or environment-specific values
- [ ] No unauthorized full-text routes (e.g. Sci-Hub) added or enabled
- [ ] Rate limits and publisher TDM terms respected
- [ ] Diff is about 400 changed lines or fewer, excluding fixtures (or the reason is explained below)

## Notes for reviewer

<!-- Trade-offs, open questions, follow-ups. -->
