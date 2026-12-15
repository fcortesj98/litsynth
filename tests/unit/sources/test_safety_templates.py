from datetime import date

import pytest

from litsynth.sources import SourceQuery
from litsynth.sources.safety import is_denied, is_denied_url
from litsynth.sources.templates import all_terms, placeholders, render


@pytest.mark.parametrize(
    "tool",
    [
        "download_scihub",
        "sci-hub_fetch",
        "Sci_Hub",
        "libgen_search",
        "annas_archive",
        "anna's archive",
        "zlib_download",
        "download_with_fallback",
        "search_google_scholar",
    ],
)
def test_denied_tools(tool: str) -> None:
    assert is_denied(tool)


@pytest.mark.parametrize(
    "tool", ["search_openalex", "search_hal", "search_annals", "search", "google_scholar_serpapi"]
)
def test_allowed_tools(tool: str) -> None:
    assert not is_denied(tool)


TEMPLATE = {
    "query": "{text}",
    "max_results": "{limit}",
    "filter": "from:{since}",
    "year": "{since_year}-",
    "params": {"engine": "x", "as_ylo": "{since_year}", "num": "{limit}"},
    "tags": ["fixed", "after {since}"],
    "flag": True,
}


def test_render_with_a_date() -> None:
    query = SourceQuery(text="rag", since=date(2023, 4, 1), limit=7)
    assert render(TEMPLATE, query) == {
        "query": "rag",
        "max_results": 7,
        "filter": "from:2023-04-01",
        "year": "2023-",
        "params": {"engine": "x", "as_ylo": "2023", "num": 7},
        "tags": ["fixed", "after 2023-04-01"],
        "flag": True,
    }


def test_render_without_a_date_drops_dated_arguments() -> None:
    assert render(TEMPLATE, SourceQuery(text="rag", limit=7)) == {
        "query": "rag",
        "max_results": 7,
        "params": {"engine": "x", "num": 7},
        "tags": ["fixed"],
        "flag": True,
    }


def test_placeholders() -> None:
    assert set(placeholders(TEMPLATE)) == {"text", "limit", "since", "since_year"}
    assert list(placeholders(3)) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "retrieval-augmented generation for industrial maintenance",
            "retrieval-augmented AND generation AND industrial AND maintenance",
        ),
        ('"RAG" (predictive) maintenance, RAG?', "RAG AND predictive AND maintenance"),
        ("RAG AND maintenance OR repair", "RAG AND maintenance AND repair"),
        ("How is RAG used in maintenance?", "RAG AND used AND maintenance"),
        ("transformers", "transformers"),
        ("the  of", "the of"),
    ],
    ids=[
        "stopword",
        "punctuation-and-repeats",
        "operators",
        "question",
        "one-word",
        "only-stopwords",
    ],
)
def test_all_terms(text: str, expected: str) -> None:
    assert all_terms(text) == expected


def test_render_text_terms() -> None:
    query = SourceQuery(text="RAG for maintenance", limit=5)
    assert render({"query": "{text_terms}", "raw": "{text}"}, query) == {
        "query": "RAG AND maintenance",
        "raw": "RAG for maintenance",
    }


@pytest.mark.parametrize(
    "url",
    [
        "https://sci-hub.se/10.1000/x",
        "http://www.libgen.is/book/1",
        "https://z-lib.org",
        "https://annas-archive.org/md5/1",
        "http://library.lol/main/1",
        "https://booksc.me/a",
        "sci-hub.ru/10.1000/x",
    ],
)
def test_denied_urls(url: str) -> None:
    assert is_denied_url(url)


@pytest.mark.parametrize(
    "url",
    [
        None,
        "",
        "https://arxiv.org/abs/2101.00001",
        "https://example.org/zlib-guide",
        "https://www.liberty.edu",
        "https://www.sciencedirect.com/x",
    ],
)
def test_allowed_urls(url: str | None) -> None:
    assert not is_denied_url(url)
