from datetime import date

import pytest

from litsynth.sources import SourceQuery
from litsynth.sources.safety import is_denied
from litsynth.sources.templates import placeholders, render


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
