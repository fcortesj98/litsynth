"""Crossref works search (https://api.crossref.org).

Crossref asks for a contact email in the user agent, which `build_http_client` adds when
``LITSYNTH_CONTACT_EMAIL`` is set. Crossref has no open-access flag, so ``is_open_access`` stays
unknown here and comes from other sources after deduplication.
"""

from collections.abc import Mapping
from typing import Any

from litsynth.core.errors import SourceError
from litsynth.core.ids import normalize_doi, normalize_orcid
from litsynth.core.models import Author, Paper, PaperIds
from litsynth.sources.base import SourceQuery
from litsynth.sources.clients._mapping import clean_text, first, identifier, parse_records
from litsynth.sources.http import SourceHttp

API_URL = "https://api.crossref.org/works"
MAX_ROWS = 200
_REVIEWED_TYPES = frozenset({"journal-article", "proceedings-article"})
#: ``update-to`` types that make a record a notice about another work, not research.
_NOTICE_TYPES = {
    "retraction": "retraction_notice",
    "withdrawal": "withdrawal",
    "correction": "correction",
    "erratum": "erratum",
    "corrigendum": "corrigendum",
    "expression_of_concern": "expression_of_concern",
}
_RETRACTING_UPDATES = frozenset({"retraction", "withdrawal", "removal"})


class CrossrefSource:
    name = "crossref"

    def __init__(self, http: SourceHttp) -> None:
        self.http = http

    async def search(self, query: SourceQuery) -> list[Paper]:
        params: dict[str, Any] = {"query": query.text, "rows": min(query.limit, MAX_ROWS)}
        if query.since is not None:
            params["filter"] = f"from-pub-date:{query.since.isoformat()}"
        body = await self.http.get_json(API_URL, params=params)
        message = body.get("message") if isinstance(body, Mapping) else None
        items = message.get("items") if isinstance(message, Mapping) else None
        if not isinstance(items, list):
            raise SourceError(self.name, "response has no 'message.items' list")
        return parse_records(self.name, items[: query.limit], parse_work)


def _update_types(value: Any) -> set[str]:
    types: set[str] = set()
    for update in value or ():
        if isinstance(update, Mapping) and isinstance(update.get("type"), str):
            types.add(update["type"].lower().replace("-", "_"))
    return types


def _year(work: Mapping[str, Any]) -> int | None:
    for field in ("published", "issued", "published-print", "published-online", "created"):
        parts = (work.get(field) or {}).get("date-parts") or [[None]]
        year = parts[0][0] if parts and parts[0] else None
        if isinstance(year, int):
            return year
    return None


def _author(raw: Mapping[str, Any]) -> Author | None:
    joined = " ".join(p for p in (raw.get("given"), raw.get("family")) if isinstance(p, str))
    name = clean_text(joined) or clean_text(raw.get("name"))
    if name is None:
        return None
    return Author(name=name, orcid=identifier(normalize_orcid, raw.get("ORCID")))


def parse_work(work: Mapping[str, Any]) -> Paper | None:
    """Map one Crossref work to a `Paper`; ``None`` if it has no title."""
    title = clean_text(first(work.get("title")))
    if title is None:
        return None
    work_type = work.get("type")
    if work_type == "posted-content" and work.get("subtype") == "preprint":
        work_type = "preprint"
    notices = [
        _NOTICE_TYPES[t] for t in sorted(_update_types(work.get("update-to"))) if t in _NOTICE_TYPES
    ]
    publication_type = notices[0] if notices else work_type
    if notices:
        peer_reviewed = None
    elif work_type in _REVIEWED_TYPES:
        peer_reviewed = True
    elif work_type in ("posted-content", "preprint"):
        peer_reviewed = False
    else:
        peer_reviewed = None
    authors = [
        a for raw in work.get("author") or () if isinstance(raw, Mapping) and (a := _author(raw))
    ]
    retracted = bool(_update_types(work.get("updated-by")) & _RETRACTING_UPDATES)
    return Paper(
        ids=PaperIds(doi=identifier(normalize_doi, work.get("DOI"))),
        title=title,
        authors=tuple(authors),
        year=_year(work),
        venue=clean_text(first(work.get("container-title"))),
        publication_type=publication_type,
        abstract=clean_text(work.get("abstract")),
        url=work.get("URL"),
        is_peer_reviewed=peer_reviewed,
        is_retracted=True if retracted else None,
        citation_count=work.get("is-referenced-by-count"),
        sources=frozenset({CrossrefSource.name}),
    )
