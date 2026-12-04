"""OpenAlex works search (https://docs.openalex.org).

The contact email goes in the user agent and as ``mailto``; an optional ``OPENALEX_API_KEY``
gives the requests their own daily budget instead of the shared anonymous one.
"""

from collections.abc import Mapping
from typing import Any

from pydantic import SecretStr

from litsynth.core.errors import SourceError
from litsynth.core.ids import (
    normalize_arxiv_id,
    normalize_doi,
    normalize_openalex_id,
    normalize_orcid,
)
from litsynth.core.models import Author, Paper, PaperIds
from litsynth.sources.base import SourceQuery
from litsynth.sources.clients._mapping import clean_text, identifier, parse_records
from litsynth.sources.http import SourceHttp

API_URL = "https://api.openalex.org/works"
#: OpenAlex caps ``per-page`` at 200.
MAX_PER_PAGE = 200
#: Work types published after review when the venue is a journal or conference.
_REVIEWED_TYPES = frozenset({"article", "conference-paper", "review", "letter"})
_REVIEWED_VENUES = frozenset({"journal", "conference"})


class OpenAlexSource:
    name = "openalex"

    def __init__(
        self, http: SourceHttp, *, api_key: SecretStr | None = None, mailto: str | None = None
    ) -> None:
        self.http = http
        self._api_key = api_key
        self._mailto = mailto

    async def search(self, query: SourceQuery) -> list[Paper]:
        params: dict[str, Any] = {"search": query.text, "per-page": min(query.limit, MAX_PER_PAGE)}
        if query.since is not None:
            params["filter"] = f"from_publication_date:{query.since.isoformat()}"
        if self._mailto:
            params["mailto"] = self._mailto
        if self._api_key:
            params["api_key"] = self._api_key.get_secret_value()
        body = await self.http.get_json(API_URL, params=params)
        results = body.get("results") if isinstance(body, Mapping) else None
        if not isinstance(results, list):
            raise SourceError(self.name, "response has no 'results' list")
        return parse_records(self.name, results[: query.limit], parse_work)


def abstract_from_index(index: Any) -> str | None:
    """Rebuild the abstract from OpenAlex's ``abstract_inverted_index`` (word -> positions)."""
    if not isinstance(index, Mapping) or not index:
        return None
    words: dict[int, str] = {}
    for word, positions in index.items():
        for position in positions or ():
            words[int(position)] = str(word)
    return " ".join(words[p] for p in sorted(words)) or None


def _peer_reviewed(work_type: str | None, venue_type: str | None) -> bool | None:
    if work_type == "preprint":
        return False
    if work_type in _REVIEWED_TYPES and venue_type in _REVIEWED_VENUES:
        return True
    return None


def parse_work(work: Mapping[str, Any]) -> Paper | None:
    """Map one OpenAlex work to a `Paper`; ``None`` if it has no title."""
    title = clean_text(work.get("title") or work.get("display_name"))
    if title is None:
        return None
    ids = work.get("ids") or {}
    location = work.get("primary_location") or {}
    venue = location.get("source") or {}
    work_type = work.get("type")
    authors = []
    for authorship in work.get("authorships") or ():
        author = authorship.get("author") or {}
        name = clean_text(author.get("display_name"))
        if name:
            authors.append(
                Author(name=name, orcid=identifier(normalize_orcid, author.get("orcid")))
            )
    open_access = work.get("open_access") or {}
    doi = identifier(normalize_doi, work.get("doi") or ids.get("doi"))
    return Paper(
        ids=PaperIds(
            doi=doi,
            arxiv=identifier(normalize_arxiv_id, ids.get("arxiv")),
            openalex=identifier(normalize_openalex_id, work.get("id") or ids.get("openalex")),
        ),
        title=title,
        authors=tuple(authors),
        year=work.get("publication_year"),
        venue=clean_text(venue.get("display_name")),
        publication_type=work_type,
        abstract=abstract_from_index(work.get("abstract_inverted_index")),
        url=location.get("landing_page_url") or (f"https://doi.org/{doi}" if doi else None),
        is_peer_reviewed=_peer_reviewed(work_type, venue.get("type")),
        is_retracted=work.get("is_retracted"),
        is_open_access=open_access.get("is_oa"),
        citation_count=work.get("cited_by_count"),
        sources=frozenset({OpenAlexSource.name}),
    )
