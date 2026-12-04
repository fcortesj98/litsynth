import json
from collections.abc import Callable
from datetime import date

import pytest
import respx
from pydantic import SecretStr

from litsynth.core.errors import SourceError
from litsynth.sources import Source, SourceHttp, SourceQuery
from litsynth.sources.clients import OpenAlexSource
from litsynth.sources.clients.openalex import API_URL, abstract_from_index, parse_work

Http = Callable[[str], SourceHttp]


@pytest.fixture
def works(fixture_text: Callable[..., str]) -> dict[str, object]:
    data: dict[str, object] = json.loads(fixture_text("sources", "openalex", "works.json"))
    return data


@respx.mock
async def test_search_maps_recorded_works(make_http: Http, works: dict[str, object]) -> None:
    route = respx.get(API_URL).respond(200, json=works)
    source = OpenAlexSource(make_http("openalex"))
    assert isinstance(source, Source)
    papers = await source.search(SourceQuery(text="rag maintenance", limit=10))

    assert [p.key for p in papers] == [
        "doi:10.1016/j.compind.2025.104289",
        "doi:10.1088/1742-6596/1228/1/012045",
        "arxiv:2309.15217",
    ]
    article, retracted, preprint = papers
    assert article.publication_type == "article"
    assert article.venue == "Computers in Industry"
    assert article.is_peer_reviewed is True
    assert article.is_open_access is True
    assert article.ids.openalex == "W4409180333"
    assert article.authors[0].orcid == "0000-0002-6076-7014"
    assert article.abstract is not None
    assert article.abstract.startswith("This paper presents a novel approach")
    assert article.sources == frozenset({"openalex"})
    assert retracted.is_retracted is True
    assert retracted.publication_type == "conference_paper"
    assert preprint.publication_type == "preprint"
    assert preprint.is_peer_reviewed is False
    assert preprint.ids.doi is None

    params = route.calls.last.request.url.params
    assert params["search"] == "rag maintenance"
    assert params["per-page"] == "10"
    assert not {"filter", "mailto", "api_key"} & set(params.keys())


@respx.mock
async def test_search_sends_filter_mailto_and_key(make_http: Http) -> None:
    route = respx.get(API_URL).respond(200, json={"results": []})
    source = OpenAlexSource(
        make_http("openalex"), api_key=SecretStr("k3y"), mailto="team@example.org"
    )
    await source.search(SourceQuery(text="rag", since=date(2023, 1, 1), limit=500 // 5))
    params = route.calls.last.request.url.params
    assert params["filter"] == "from_publication_date:2023-01-01"
    assert params["mailto"] == "team@example.org"
    assert params["api_key"] == "k3y"


@respx.mock
async def test_search_truncates_to_the_limit(make_http: Http, works: dict[str, object]) -> None:
    respx.get(API_URL).respond(200, json=works)
    papers = await OpenAlexSource(make_http("openalex")).search(SourceQuery(text="rag", limit=1))
    assert len(papers) == 1


@pytest.mark.parametrize("body", [{"error": "x"}, [1, 2], {"results": "none"}])
@respx.mock
async def test_unexpected_body_is_a_source_error(make_http: Http, body: object) -> None:
    respx.get(API_URL).respond(200, json=body)
    with pytest.raises(SourceError, match="no 'results' list"):
        await OpenAlexSource(make_http("openalex")).search(SourceQuery(text="rag"))


def test_abstract_from_index() -> None:
    assert abstract_from_index({"world": [1], "Hello": [0], "again": [3, 2]}) == (
        "Hello world again again"
    )
    assert abstract_from_index(None) is None
    assert abstract_from_index({}) is None
    assert abstract_from_index({"x": []}) is None


def test_parse_work_minimal_and_untitled() -> None:
    assert parse_work({"title": None, "display_name": ""}) is None
    paper = parse_work(
        {
            "display_name": "Only a <i>title</i>",
            "doi": "not-a-doi",
            "type": "book-chapter",
            "authorships": [{"author": {"display_name": ""}}, {"author": None}],
        }
    )
    assert paper is not None
    assert paper.title == "Only a title"
    assert paper.ids.doi is None
    assert paper.authors == ()
    assert paper.is_peer_reviewed is None
    assert paper.is_open_access is None
    assert paper.url is None
