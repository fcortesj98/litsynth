"""Helpers shared by the direct clients to map API records into `Paper` fields."""

import html
import logging
import re
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from pydantic import ValidationError

from litsynth.core.errors import InvalidIdentifierError
from litsynth.core.models import Paper

logger = logging.getLogger(__name__)

_TAGS = re.compile(r"<[^>]+>")
_SPACES = re.compile(r"\s+")


def identifier(normalize: Callable[[str], str], raw: Any) -> str | None:
    """``raw`` normalized, or ``None`` if missing or malformed: a bad ID never drops a paper."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return normalize(raw)
    except InvalidIdentifierError:
        logger.debug("ignoring malformed identifier %r", raw)
        return None


def clean_text(value: Any) -> str | None:
    """Plain text from a string that may hold markup (JATS, HTML) or entities."""
    if not isinstance(value, str):
        return None
    text = _SPACES.sub(" ", html.unescape(_TAGS.sub(" ", value))).strip()
    return text or None


def first(value: Any) -> Any:
    """The first item of a list, or the value itself; ``None`` for an empty list."""
    if isinstance(value, list):
        return value[0] if value else None
    return value


def parse_records(
    source: str, records: Iterable[Any], parse: Callable[[Mapping[str, Any]], Paper | None]
) -> list[Paper]:
    """Parse each record, skipping (and logging) any that cannot become a `Paper`."""
    papers: list[Paper] = []
    for record in records:
        if not isinstance(record, Mapping):
            logger.warning("%s: skipping a result that is not an object", source)
            continue
        try:
            paper = parse(record)
        except (ValidationError, TypeError, ValueError, KeyError) as error:
            logger.warning("%s: skipping a result that could not be parsed: %s", source, error)
            continue
        if paper is not None:
            papers.append(paper)
    return papers
