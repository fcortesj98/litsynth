import json
from collections.abc import Callable
from datetime import date

import pytest
import respx

from litsynth.core.errors import SourceError
from litsynth.sources import Source, SourceHttp, SourceQuery
from litsynth.sources.clients import CrossrefSource
from litsynth.sources.clients.crossref import API_URL, parse_work

Http = Callable[[str], SourceHttp]


@pytest.fixture
def works(fixture_text: Callable[..., str]) -> dict[str, object]:
    data: dict[str, object] = json.loads(fixture_text("sources", "crossref", "works.json"))
    return data


@respx.mock
async def test_search_maps_recorded_works(make_http: Http, works: dict[str, object]) -> None:
    route = respx.get(API_URL).respond(200, json=works)
    source = CrossrefSource(make_http("crossref"))
    assert isinstance(source, Source)
    papers = await source.search(SourceQuery(text="rag maintenance", since=date(2023, 1, 1)))

    assert len(papers) == 4
    article, second, other, notice = papers
    assert article.key == "doi:10.65479/joinetech.29"
    assert article.publication_type == "journal_article"
    assert article.is_peer_reviewed is True
    assert article.authors[0].name == "Salvador Perez-Garcia"
    assert article.abstract is not None
    assert "<" not in article.abstract
    assert article.is_open_access is None
    assert article.sources == frozenset({"crossref"})
    assert second.year == 2026
    assert other.publication_type == "other"
    assert other.is_peer_reviewed is None
    assert other.authors == ()
    assert notice.publication_type == "retraction_notice"
    assert notice.is_peer_reviewed is None
    assert notice.authors[0].name == "The PLOS ONE Editors"

    params = route.calls.last.request.url.params
    assert params["query"] == "rag maintenance"
    assert params["rows"] == "25"
    assert params["filter"] == "from-pub-date:2023-01-01"


@respx.mock
async def test_search_without_since_and_truncated(
    make_http: Http, works: dict[str, object]
) -> None:
    route = respx.get(API_URL).respond(200, json=works)
    papers = await CrossrefSource(make_http("crossref")).search(SourceQuery(text="rag", limit=2))
    assert len(papers) == 2
    assert "filter" not in route.calls.last.request.url.params


@pytest.mark.parametrize("body", [{"message": {}}, {"message": "x"}, []])
@respx.mock
async def test_unexpected_body_is_a_source_error(make_http: Http, body: object) -> None:
    respx.get(API_URL).respond(200, json=body)
    with pytest.raises(SourceError, match=r"message\.items"):
        await CrossrefSource(make_http("crossref")).search(SourceQuery(text="rag"))


def test_retracted_work_and_preprint() -> None:
    retracted = parse_work(
        {
            "DOI": "10.1000/abc",
            "title": ["Retracted study"],
            "type": "journal-article",
            "updated-by": [{"type": "retraction"}, "junk"],
            "issued": {"date-parts": [[None]]},
            "created": {"date-parts": [[2021, 5]]},
        }
    )
    assert retracted is not None
    assert retracted.is_retracted is True
    assert retracted.year == 2021
    preprint = parse_work(
        {"title": ["Draft"], "type": "posted-content", "subtype": "preprint", "author": ["x"]}
    )
    assert preprint is not None
    assert preprint.publication_type == "preprint"
    assert preprint.is_peer_reviewed is False
    assert preprint.is_retracted is None
    assert preprint.year is None
    assert preprint.authors == ()


def test_correction_notice_and_untitled() -> None:
    assert parse_work({"title": []}) is None
    notice = parse_work(
        {
            "title": ["Correction to: A study"],
            "type": "journal-article",
            "update-to": [{"type": "correction"}],
            "author": [{"given": "Ada", "family": "Lovelace", "ORCID": "bad"}, {"family": ""}],
        }
    )
    assert notice is not None
    assert notice.publication_type == "correction"
    assert notice.is_peer_reviewed is None
    assert [a.name for a in notice.authors] == ["Ada Lovelace"]
    assert notice.authors[0].orcid is None
