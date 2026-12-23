import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from mcp.types import CallToolResult, ImageContent, TextContent

from litsynth.core.models import PaperIds
from litsynth.sources.config import SourcesConfig
from litsynth.sources.parsing import (
    ToolResultError,
    clean_text,
    extract_records,
    identifier,
    lookup,
    parse_record,
    parse_records,
)

SHIPPED = SourcesConfig.load(Path(__file__).parents[3] / "config" / "sources.yaml")


def recorded(fixture_text: Callable[..., str], name: str) -> CallToolResult:
    return CallToolResult.model_validate(
        json.loads(fixture_text("sources", "paper_search", f"{name}.json"))
    )


def text_result(*texts: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=t) for t in texts])


@pytest.mark.parametrize(
    ("tool", "id_type", "fields", "keys"),
    [
        (
            "search_openalex",
            "openalex",
            {},
            [
                "doi:10.1016/j.compind.2025.104289",
                "doi:10.1016/j.jmsy.2026.02.016",
                "doi:10.1109/ictmod66732.2025.11371787",
            ],
        ),
        (
            "search_crossref",
            None,
            {"publication_type": "categories"},
            [
                "doi:10.5040/9781350865778",
                "doi:10.1109/icsme58944.2024.00040",
                "doi:10.21203/rs.3.rs-11333020/v1",
            ],
        ),
        ("search_arxiv", "arxiv", {}, ["arxiv:2506.06962", "arxiv:2504.13684", "arxiv:2504.17204"]),
    ],
)
def test_recorded_results(
    fixture_text: Callable[..., str],
    tool: str,
    id_type: Any,
    fields: dict[str, str],
    keys: list[str],
) -> None:
    result = recorded(fixture_text, tool)
    papers = parse_records(extract_records(result), source="s", id_type=id_type, fields=fields)
    assert [p.key for p in papers] == keys
    # The text content gives the same papers when there is no structured content.
    text_only = result.model_copy(update={"structuredContent": None})
    again = parse_records(extract_records(text_only), source="s", id_type=id_type, fields=fields)
    assert again == papers


def test_recorded_field_mapping(fixture_text: Callable[..., str]) -> None:
    openalex = parse_records(
        extract_records(recorded(fixture_text, "search_openalex")),
        source="openalex",
        id_type="openalex",
    )[0]
    assert openalex.ids.openalex == "W4409180333"
    assert openalex.year == 2025
    assert openalex.authors[2].name == "Mathias K\u00fchn"
    assert openalex.citation_count == 23
    assert openalex.is_open_access is True
    assert openalex.sources == frozenset({"openalex"})
    assert openalex.abstract is not None
    crossref = parse_records(
        extract_records(recorded(fixture_text, "search_crossref")),
        source="crossref",
        fields={"publication_type": "categories"},
    )[1]
    assert crossref.publication_type == "proceedings_article"
    assert crossref.venue is not None
    assert crossref.venue.startswith("2024 IEEE International Conference")
    hal = parse_records(extract_records(recorded(fixture_text, "search_hal")), source="hal")
    assert [p.year for p in hal] == [2026, 2026, 2025]
    assert hal[0].key.startswith("title:")


def test_recorded_pubmed_search(fixture_text: Callable[..., str]) -> None:
    data = json.loads(fixture_text("sources", "pubmed_search", "unified_search_pubmed.json"))
    papers = parse_records(
        extract_records(CallToolResult.model_validate(data)),
        source="pubmed",
        id_type="pmid",
        fields=SHIPPED.sources["pubmed"].fields,
    )
    assert [p.ids.pmid for p in papers] == ["39322420", "39634180", "39989345"]
    assert [p.publication_type for p in papers] == [
        "review",
        "randomized_controlled_trial",
        "review",
    ]
    assert [p.is_open_access for p in papers] == [True, True, False]
    assert all(p.abstract for p in papers)
    first = papers[0]
    assert first.key == "doi:10.1093/eurheartj/ehae619"
    assert first.year == 2024
    assert first.venue == "European heart journal"
    assert first.authors[0].name == "Thangaraj Phyllis M"
    assert first.url == "https://pubmed.ncbi.nlm.nih.gov/39322420/"


def test_recorded_europe_pmc_search(fixture_text: Callable[..., str]) -> None:
    papers = parse_records(
        extract_records(recorded(fixture_text, "search_europepmc")),
        source="europe_pmc",
        id_type="pmid",
        fields=SHIPPED.sources["europe_pmc"].fields,
    )
    # A preprint has no PubMed ID: its own ID is dropped and the DOI kept.
    assert [p.ids.pmid for p in papers] == [None, "43092638", "43155089"]
    assert papers[0].key == "doi:10.20944/preprints202611.2979.v1"
    assert papers[0].abstract is not None
    assert papers[0].abstract.startswith("Background: Randomized trials")
    assert [p.is_open_access for p in papers] == [False, True, True]
    assert [p.year for p in papers] == [2026, 2026, 2026]
    assert len(papers[1].authors) == 8
    assert papers[2].abstract is None


def test_an_answer_cut_by_the_server_is_an_error() -> None:
    cut = text_result('{"status": "truncated", "articles": [{"title": "Only one"}]}')
    with pytest.raises(ToolResultError, match="lower `max_limit`"):
        extract_records(cut)


def test_documented_google_scholar(fixture_text: Callable[..., str]) -> None:
    data = json.loads(fixture_text("sources", "serpapi", "documented_google_scholar.json"))
    result = CallToolResult.model_validate(data)
    fields = {
        "abstract": "snippet",
        "authors": "publication_info.authors",
        "year": "publication_info.summary",
        "citation_count": "inline_links.cited_by.total",
    }
    records = extract_records(result, "organic_results")
    papers = parse_records(records, source="google_scholar", fields=fields)
    first, second = papers
    assert first.year == 2024
    assert [a.name for a in first.authors] == ["A Author", "B Author"]
    assert first.citation_count == 12
    assert first.url == "https://example.org/papers/rag-maintenance"
    assert first.key.startswith("title:")
    assert (second.year, second.authors, second.citation_count) == (2023, (), None)
    text_only = result.model_copy(update={"structuredContent": None})
    assert extract_records(text_only, "organic_results") == records


@pytest.mark.parametrize(
    "result",
    [
        CallToolResult(content=[], structuredContent={"result": '{"organic_results": 3}'}),
        CallToolResult(content=[], structuredContent={"result": "[1, 2]"}),
    ],
)
def test_results_path_without_a_list(result: CallToolResult) -> None:
    with pytest.raises(ToolResultError, match="organic_results"):
        extract_records(result, "organic_results")


@pytest.mark.parametrize("path", ["organic_results", None])
def test_a_search_that_found_nothing(path: str | None) -> None:
    """SerpApi leaves the list out and says so under ``error``."""
    message = "Google hasn't returned any results for this query."
    answer = json.dumps({"error": message})
    assert extract_records(text_result(answer), path) == []
    wrapped = CallToolResult(content=[], structuredContent={"result": answer})
    assert extract_records(wrapped, path) == []
    with_list = text_result(json.dumps({"error": message, "organic_results": [{"title": "T"}]}))
    assert extract_records(with_list, "organic_results") == [{"title": "T"}]


@pytest.mark.parametrize("path", ["organic_results", None])
@pytest.mark.parametrize(
    "answer",
    [
        {"error": "We couldn't get valid results for this search. Please try again later."},
        {"error": "Your account has run out of searches."},
        {"error": {"code": 500}},
        {"related_searches": []},
    ],
)
def test_other_answers_without_a_list_are_failures(
    answer: dict[str, object], path: str | None
) -> None:
    with pytest.raises(ToolResultError):
        extract_records(text_result(json.dumps(answer)), path)


def test_extract_records_shapes() -> None:
    record = {"title": "T"}
    assert extract_records(CallToolResult(content=[], structuredContent={"papers": [record]})) == [
        record
    ]
    assert extract_records(text_result(json.dumps({"results": [record]}))) == [record]
    assert extract_records(text_result(json.dumps(record))) == [record]
    assert extract_records(text_result(str([record]))) == [record]
    assert extract_records(text_result(json.dumps(record), json.dumps(record))) == [record] * 2
    assert extract_records(CallToolResult(content=[])) == []
    image = ImageContent(type="image", data="", mimeType="image/png")
    assert extract_records(CallToolResult(content=[image])) == []


@pytest.mark.parametrize(
    "result",
    [
        text_result("no results found"),
        text_result("{not json"),
        text_result("a", "b"),
        CallToolResult(content=[], structuredContent={"count": 3}),
    ],
)
def test_extract_records_without_a_list(result: CallToolResult) -> None:
    with pytest.raises(ToolResultError):
        extract_records(result)


def test_lookup_paths_and_literals() -> None:
    record = {"a": "", "b": {"c": 1}, "extra": "{'venue': 'V', 'n': [1]}", "j": '{"x": [2]}'}
    assert lookup(record, "a|b.c") == 1
    assert lookup(record, "extra.venue") == "V"
    assert lookup(record, "extra.n") == [1]
    assert lookup(record, "j.x") == [2]
    assert lookup(record, "missing|a|b.c.d") is None
    assert lookup({"s": "[unclosed"}, "s") == "[unclosed"
    assert lookup({"a": "Unknown", "b": "N/A", "c": "x"}, "a|b|c") == "x"


def test_parse_record_variants() -> None:
    paper = parse_record(
        {
            "display_name": "<b>A</b> &amp; B",
            "author": [{"name": "Ada"}, "Grace", {"name": ""}, 3],
            "year": 2020,
            "doi": "bad doi",
            "id": "2101.00001",
            "type": "Journal Article",
            "open_access": "yes",
            "citations": -1,
            "link": "https://example.org/a",
        },
        source="x",
        id_type="arxiv",
    )
    assert paper is not None
    assert paper.title == "A & B"
    assert [a.name for a in paper.authors] == ["Ada", "Grace"]
    assert paper.year == 2020
    assert paper.key == "arxiv:2101.00001"
    assert paper.publication_type == "journal_article"
    assert paper.is_open_access is None
    assert paper.citation_count is None
    assert paper.url == "https://example.org/a"
    minimal = parse_record(
        {"title": "T", "authors": 5, "year": "n.d.", "url": 3, "type": 1}, source="x"
    )
    assert minimal is not None
    assert (minimal.authors, minimal.year, minimal.url, minimal.publication_type) == (
        (),
        None,
        None,
        None,
    )
    assert parse_record({"title": " "}, source="x") is None
    with_doi = parse_record(
        {"title": "T", "doi": "10.1000/X", "id": "10.1000/x"}, source="x", id_type="doi"
    )
    assert with_doi is not None
    assert with_doi.ids.doi == "10.1000/x"


def test_the_link_gives_the_identifier_only_if_the_record_has_none() -> None:
    record = {"title": "A paper", "url": "https://example.org/doi/10.1000/xyz"}
    found = parse_record(record, source="web")
    assert found is not None
    assert found.ids == PaperIds(doi="10.1000/xyz")
    own = parse_record({**record, "doi": "10.1000/own"}, source="web")
    assert own is not None
    assert own.ids == PaperIds(doi="10.1000/own")


def test_parse_records_skips_bad_records(caplog: pytest.LogCaptureFixture) -> None:
    records = [{"title": "Kept"}, "text", {"title": "T", "year": 3000}, {"title": None}]
    with caplog.at_level(logging.WARNING):
        papers = parse_records(records, source="x")
    assert [p.title for p in papers] == ["Kept"]
    assert "not an object" in caplog.text
    assert "could not be parsed" in caplog.text


def test_helpers() -> None:
    assert clean_text("<jats:p>A\n <i>b</i></jats:p>") == "A b"
    assert clean_text("<p></p>") is None
    assert clean_text(None) is None
    assert identifier("doi", "https://doi.org/10.1000/XYZ") == "10.1000/xyz"
    assert identifier("doi", "nope") is None
    assert identifier("doi", 4) is None


def test_documented_google_web(fixture_text: Callable[..., str]) -> None:
    data = json.loads(fixture_text("sources", "serpapi", "documented_google_web.json"))
    records = extract_records(CallToolResult.model_validate(data), "organic_results")
    first, second = parse_records(records, source="google_web", fields={"abstract": "snippet"})
    assert first.title.startswith("Predictive maintenance with language models")
    assert first.url == "https://example.org/reports/llm-maintenance-white-paper"
    assert first.year == 2024
    assert first.abstract is not None
    assert first.abstract.startswith("This white paper")
    assert (second.year, second.authors) == (None, ())


def test_recorded_tavily_search(fixture_text: Callable[..., str]) -> None:
    """Tavily's RFC 2822 ``published_date`` gives the year; a result without one has none."""
    data = json.loads(fixture_text("sources", "litsynth_web", "tavily_search.json"))
    records = extract_records(CallToolResult.model_validate(data))
    papers = parse_records(records, source="tavily", fields={"abstract": "content"})
    assert [p.year for p in papers] == [2026, 2026, None]
    assert papers[0].url == "https://dl.acm.org/doi/10.1145/3804601.3804798"
    assert papers[0].abstract is not None


@pytest.mark.parametrize("date", ["3 days ago", "2 months ago", "1 week ago"])
def test_relative_web_date_gives_no_year(date: str) -> None:
    """A relative date ("3 days ago") holds no year; it is never turned into one."""
    paper = parse_record({"title": "T", "date": date}, source="google_web")
    assert paper is not None
    assert paper.year is None
