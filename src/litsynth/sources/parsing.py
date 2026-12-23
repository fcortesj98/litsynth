"""The generic parser: one MCP tool result to `Paper` records, for any server.

A tool result is read from its structured content, or else from its text content as JSON. The
records are a list, or a list under ``papers``, ``results``, ``data`` or ``items``. Each `Paper`
field is read from the first non-empty of a few record paths (`DEFAULT_FIELDS`), which a source
can override in ``config/sources.yaml``. A path is dotted (``extra.container_title``), and a
string that holds a JSON or Python literal is decoded on the way, as some servers serialize
nested objects that way.

A record that cannot become a `Paper` is skipped with a warning, and a malformed identifier is
dropped without dropping the paper.
"""

import ast
import html
import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from mcp.types import CallToolResult, TextContent
from pydantic import ValidationError

from litsynth.core.errors import InvalidIdentifierError
from litsynth.core.ids import (
    ids_from_url,
    normalize_arxiv_id,
    normalize_doi,
    normalize_openalex_id,
    normalize_pmcid,
    normalize_pmid,
    normalize_s2_id,
)
from litsynth.core.models import Author, IdType, Paper, PaperIds

logger = logging.getLogger(__name__)

#: Paper field -> record paths tried in order (``|``-separated).
DEFAULT_FIELDS: dict[str, str] = {
    "title": "title|display_name",
    "authors": "authors|author",
    "abstract": "abstract|summary",
    "doi": "doi",
    "id": "paper_id|id",
    "year": "year|published_date|publication_date|date",
    "venue": "venue|journal|extra.container_title",
    "url": "url|link",
    "publication_type": "publication_type|type",
    "is_open_access": "is_open_access|open_access|extra.is_oa",
    "citation_count": "citation_count|citations",
}
_RECORD_LISTS = ("papers", "results", "data", "items", "articles")
_NORMALIZERS: dict[IdType, Callable[[str], str]] = {
    "doi": normalize_doi,
    "arxiv": normalize_arxiv_id,
    "openalex": normalize_openalex_id,
    "s2": normalize_s2_id,
    "pmid": normalize_pmid,
    "pmcid": normalize_pmcid,
}
_TAGS = re.compile(r"<[^>]+>")
_SPACES = re.compile(r"\s+")
_YEAR = re.compile(r"(?<!\d)(1[5-9]\d\d|20\d\d)(?!\d)")
#: How a server says, under ``error``, that a search worked but found nothing. SerpApi does so
#: and leaves the list out (https://serpapi.com/api-status-and-error-codes).
_NO_RESULTS = re.compile(r"\bhasn.t returned any results\b|\bno results found\b", re.IGNORECASE)


#: Placeholder strings some servers send instead of leaving a field out.
_NULL_TEXT = frozenset({"unknown", "n/a", "na", "none", "null"})


def _is_null_text(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() in _NULL_TEXT


class ToolResultError(ValueError):
    """A tool result holds no list of records."""


def _decode(value: Any) -> Any:
    """``value``, or the JSON/Python literal it holds if it is such a string."""
    if not isinstance(value, str) or value[:1] not in "[{":
        return value
    try:
        return json.loads(value)
    except ValueError:
        pass
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return value


def extract_records(result: CallToolResult, results_path: str | None = None) -> list[Any]:
    """The records in a tool result. Raises `ToolResultError` if there is no list, or if the
    server says it cut the list to fit its size limit (``"status": "truncated"``). An answer
    without a list whose ``error`` says that nothing was found holds no records.

    ``results_path`` (dotted) names the list when it is not under a usual key.
    """
    data: Any = result.structuredContent
    if isinstance(data, Mapping) and set(data) == {"result"}:
        data = data["result"]
    if data is None:
        texts = [_decode(c.text) for c in result.content if isinstance(c, TextContent)]
        if len(texts) == 1:
            data = texts[0]
        elif texts and all(isinstance(t, Mapping) for t in texts):
            data = texts
        elif not texts:
            data = []
    data = _decode(data)
    if isinstance(data, Mapping) and data.get("status") == "truncated":
        raise ToolResultError("the answer was too long and the server cut it; lower `max_limit`")
    if results_path is not None:
        found = lookup(data, results_path) if isinstance(data, Mapping) else None
        if isinstance(found, list):
            return found
        if _found_nothing(data):
            return []
        raise ToolResultError(f"tool result has no list at {results_path!r}")
    if isinstance(data, Mapping):
        for key in _RECORD_LISTS:
            if isinstance(data.get(key), list):
                return list(data[key])
        if "title" in data:
            return [data]
    if isinstance(data, list):
        return data
    if _found_nothing(data):
        return []
    raise ToolResultError("tool result holds no list of records")


def _found_nothing(data: Any) -> bool:
    error = data.get("error") if isinstance(data, Mapping) else None
    return isinstance(error, str) and _NO_RESULTS.search(error) is not None


def lookup(record: Mapping[str, Any], paths: str) -> Any:
    """The first non-empty value among ``|``-separated dotted ``paths``."""
    for path in paths.split("|"):
        value: Any = record
        for part in path.split("."):
            value = _decode(value)
            value = value.get(part) if isinstance(value, Mapping) else None
        if value not in (None, "", [], {}) and not _is_null_text(value):
            return _decode(value)
    return None


def clean_text(value: Any) -> str | None:
    """Plain text from a string that may hold markup (JATS, HTML) or entities."""
    if not isinstance(value, str):
        return None
    text = _SPACES.sub(" ", html.unescape(_TAGS.sub(" ", value))).strip()
    return text or None


def identifier(id_type: IdType, raw: Any) -> str | None:
    """``raw`` normalized, or ``None`` if missing or malformed: a bad ID never drops a paper."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return _NORMALIZERS[id_type](raw)
    except InvalidIdentifierError:
        logger.debug("ignoring malformed %s identifier %r", id_type, raw)
        return None


def _authors(value: Any) -> tuple[Author, ...]:
    items = value.split(";") if isinstance(value, str) else value
    if not isinstance(items, Sequence) or isinstance(items, str):
        return ()
    authors: list[Author] = []
    for item in items:
        name = clean_text(item.get("name") if isinstance(item, Mapping) else item)
        if name:
            authors.append(Author(name=name))
    return tuple(authors)


def _year(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    match = _YEAR.search(value) if isinstance(value, str) else None
    return int(match.group(1)) if match else None


def parse_record(
    record: Mapping[str, Any],
    *,
    source: str,
    id_type: IdType | None = None,
    fields: Mapping[str, str] | None = None,
) -> Paper | None:
    """Map one record to a `Paper`; ``None`` if it has no title."""
    paths = {**DEFAULT_FIELDS, **(fields or {})}

    def get(name: str) -> Any:
        return lookup(record, paths[name])

    title = clean_text(get("title"))
    if title is None:
        return None
    ids: dict[str, str | None] = {"doi": identifier("doi", get("doi"))}
    if id_type is not None:
        ids[id_type] = ids.get(id_type) or identifier(id_type, str(get("id") or ""))
    open_access = get("is_open_access")
    citations = get("citation_count")
    publication_type = get("publication_type")
    url = get("url")
    if isinstance(url, str) and not any(ids.values()):
        ids.update(ids_from_url(url))
    return Paper(
        ids=PaperIds.model_validate(ids),
        title=title,
        authors=_authors(get("authors")),
        year=_year(get("year")),
        venue=clean_text(get("venue")),
        publication_type=publication_type if isinstance(publication_type, str) else None,
        abstract=clean_text(get("abstract")),
        url=url if isinstance(url, str) else None,
        is_open_access=open_access if isinstance(open_access, bool) else None,
        citation_count=citations if isinstance(citations, int) and citations >= 0 else None,
        sources=frozenset({source}),
    )


def parse_records(
    records: Sequence[Any],
    *,
    source: str,
    id_type: IdType | None = None,
    fields: Mapping[str, str] | None = None,
) -> list[Paper]:
    """Parse each record, skipping (and logging) any that cannot become a `Paper`."""
    papers: list[Paper] = []
    for record in records:
        if not isinstance(record, Mapping):
            logger.warning("%s: skipping a result that is not an object", source)
            continue
        try:
            paper = parse_record(record, source=source, id_type=id_type, fields=fields)
        except (ValidationError, TypeError, ValueError) as error:
            logger.warning("%s: skipping a result that could not be parsed: %s", source, error)
            continue
        if paper is not None:
            papers.append(paper)
    return papers
