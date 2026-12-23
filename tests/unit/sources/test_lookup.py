"""Abstract lookups through the pool and FastMCP's in-memory client (no network)."""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session

from litsynth.core.errors import SourceConfigError, SourceError
from litsynth.sources import McpSourcePool, SourcesConfig
from litsynth.sources.base import ABSTRACTS
from litsynth.sources.server_log import WatchedSession

CONFIG = Path(__file__).parents[3] / "config" / "sources.yaml"
filters: list[str] = []


@pytest.fixture(autouse=True)
def _reset() -> None:
    filters.clear()


@asynccontextmanager
async def open_session(server: str) -> AsyncIterator[ClientSession]:
    fake = FastMCP("fake")

    @fake.tool()
    def search_openalex(query: str, max_results: int, filter: str) -> list[dict[str, Any]]:
        assert (query, max_results) == ("", 100)
        filters.append(filter)
        return [
            {"title": "A", "doi": "10.5555/A", "abstract": "<p>Abstract A.</p>"},
            {"title": "B", "doi": "10.5555/b", "abstract": ""},
            {"title": "Not asked", "doi": "10.5555/z", "abstract": "Abstract Z."},
        ]

    @fake.tool()
    def search_text(filter: str) -> str:
        return "no records here"

    async with create_connected_server_and_client_session(fake) as session:
        yield session


def config(**changes: Any) -> SourcesConfig:
    """The shipped lookup, on a fake server."""
    shipped = SourcesConfig.load(CONFIG)
    lookup = shipped.abstracts["openalex_by_doi"].model_copy(update=changes)
    return shipped.model_copy(update={"abstracts": {"lookup": lookup}})


def pool(cfg: SourcesConfig, opener: Callable[[str], Any] = open_session) -> McpSourcePool:
    return McpSourcePool(cfg, kinds=ABSTRACTS, environ={}, open_session=opener)


async def test_the_shipped_lookup_returns_abstracts_by_doi() -> None:
    async with pool(config()) as opened:
        assert (opened.sources, opened.routes, opened.skipped_lookups) == ({}, {}, {})
        lookup = opened.lookups["lookup"]
        assert lookup.batch_size == 50
        assert opened.lookup_timeout("lookup") == 90.0
        # A DOI with a comma would break the filter, so it is not asked for.
        found = await lookup.find(["10.5555/a", "10.5555/b", "10.5555/c,d"])
        assert await lookup.find(["10.5555/c,d"]) == {}
    assert found == {"10.5555/a": "Abstract A."}
    assert filters == ["doi:10.5555/a|10.5555/b"]


async def test_an_unreadable_answer_is_a_source_error() -> None:
    changes = {"tool": "search_text", "arguments": {"filter": "{dois}"}}
    async with pool(config(**changes)) as opened:
        with pytest.raises(SourceError, match="no list of records"):
            await opened.lookups["lookup"].find(["10.5555/a"])


async def test_a_lookup_whose_server_fails_says_why() -> None:
    @asynccontextmanager
    async def broken(server: str) -> AsyncIterator[ClientSession]:
        raise ConnectionError("down")
        yield  # pragma: no cover

    async with pool(config(), broken) as opened:
        with pytest.raises(SourceError, match="could not start"):
            await opened.lookups["lookup"].find(["10.5555/a"])


def test_the_shipped_lookup_finds_errors_in_the_server_log() -> None:
    shipped = SourcesConfig.load(CONFIG)
    assert list(shipped.enabled_lookups) == ["openalex_by_doi"]
    lookup = shipped.abstracts["openalex_by_doi"]
    opened = McpSourcePool(shipped, kinds=ABSTRACTS, environ={})
    opened._sessions["paper_search"] = object()  # type: ignore[assignment]
    assert isinstance(opened._session_for(lookup), WatchedSession)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ('{filter: "doi:10.5555/a"}', "must use {dois}"),
        ('{filter: "{dois} {text}"}', "must use {dois}"),
        ('{filter: "{dois"}', "invalid argument template"),
    ],
)
def test_invalid_lookups(tmp_path: Path, arguments: str, message: str) -> None:
    path = tmp_path / "sources.yaml"
    path.write_text(
        "servers: {s: {command: x}}\n"
        f"abstracts: {{a: {{server: s, tool: t, arguments: {arguments}}}}}\n",
        encoding="utf-8",
    )
    with pytest.raises(SourceConfigError, match=message):
        SourcesConfig.load(path)
