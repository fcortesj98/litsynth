"""Tool arguments from YAML templates: ``{text}``, ``{limit}``, ``{since}``, ``{since_year}``.

A value that is exactly ``"{limit}"`` becomes an integer. An argument whose template uses a
``since`` placeholder is left out when the query has no date, so sources without a date filter
need no special case.
"""

import string
from collections.abc import Iterator
from typing import Any

from litsynth.sources.base import SourceQuery

PLACEHOLDERS = frozenset({"text", "limit", "since", "since_year"})
_DATED = frozenset({"since", "since_year"})
_FORMATTER = string.Formatter()


def placeholders(template: Any) -> Iterator[str]:
    """Every placeholder name used anywhere in ``template``."""
    if isinstance(template, str):
        for _, name, _, _ in _FORMATTER.parse(template):
            if name is not None:
                yield name
    elif isinstance(template, dict):
        for value in template.values():
            yield from placeholders(value)
    elif isinstance(template, list | tuple):
        for value in template:
            yield from placeholders(value)


def _dropped(value: Any, query: SourceQuery) -> bool:
    """A string that needs a date the query lacks. Containers are kept and rendered."""
    return (
        query.since is None
        and isinstance(value, str)
        and any(name in _DATED for name in placeholders(value))
    )


def render(template: Any, query: SourceQuery) -> Any:
    """``template`` with its placeholders filled from ``query``."""
    if isinstance(template, dict):
        return {k: render(v, query) for k, v in template.items() if not _dropped(v, query)}
    if isinstance(template, list | tuple):
        return [render(v, query) for v in template if not _dropped(v, query)]
    if not isinstance(template, str):
        return template
    if template == "{limit}":
        return query.limit
    return template.format(
        text=query.text,
        limit=query.limit,
        since=query.since.isoformat() if query.since else "",
        since_year=query.since.year if query.since else "",
    )
