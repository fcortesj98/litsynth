"""Full-text routes: configuration, the route runner on recorded results, and routes in the pool."""

import json
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import CallToolResult
from pydantic import ValidationError

from litsynth.core.errors import SourceConfigError, SourceError
from litsynth.core.models import PaperIds
from litsynth.sources import McpSourcePool, RateLimiter, SourcesConfig
from litsynth.sources.base import FULLTEXT
from litsynth.sources.config import RouteConfig, ServerConfig
from litsynth.sources.fulltext import (
    McpRoute,
    UnavailableRoute,
    result_text,
    route_values,
    saved_pdf,
)
from litsynth.sources.mcp import server_env
from litsynth.sources.templates import fill
from litsynth.testing.pdf import make_pdf

LONG_TEXT = "A full article paragraph about maintenance. " * 120


def route(**spec: Any) -> RouteConfig:
    base: dict[str, Any] = {
        "server": "fake",
        "tool": "read_fake",
        "needs": ["doi"],
        "arguments": {"doi": "{doi}"},
    }
    return RouteConfig.model_validate(base | spec)


def recorded(fixture_text: Callable[..., str], name: str) -> CallToolResult:
    return CallToolResult.model_validate(json.loads(fixture_text("sources", "fulltext", name)))


# --- configuration -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"arguments": {"q": "{title}"}}, "unknown placeholders"),
        ({"arguments": {"id": "{pmid}"}}, "`needs` must list them"),
        ({"needs": ["arxiv"], "arguments": {}, "doi_prefixes": ["10.1016/"]}, "needs `doi`"),
        ({"doi_prefixes": ["11.1016/"]}, "start with '10.'"),
        ({"needs": []}, "at least 1"),
        ({"arguments": {"q": "{"}}, "invalid argument template"),
    ],
)
def test_invalid_routes(spec: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        route(**spec)


def test_denied_tools_are_refused_as_routes() -> None:
    with pytest.raises(SourceConfigError, match="never called"):
        route(tool="download_scihub")


@pytest.mark.parametrize(
    ("ids", "accepted"),
    [
        (PaperIds(doi="10.1016/j.x.2024.1"), True),
        (PaperIds(doi="10.1002/x.1"), False),
        (PaperIds(arxiv="2101.00001"), False),
    ],
)
def test_route_accepts_needed_identifiers_and_prefixes(ids: PaperIds, accepted: bool) -> None:
    assert route(doi_prefixes=["10.1016/"]).accepts(ids) is accepted


def test_routes_are_validated_against_servers_and_ordered() -> None:
    raw: dict[str, Any] = {
        "servers": {"fake": {"command": "x"}, "off": {"command": "y", "enabled": False}},
        "fulltext": {
            "b": {"server": "fake", "tool": "t", "needs": ["doi"], "arguments": {}},
            "a": {"server": "off", "tool": "t", "needs": ["doi"], "arguments": {}},
            "c": {
                "server": "fake",
                "tool": "t",
                "needs": ["doi"],
                "arguments": {},
                "enabled": False,
            },
        },
    }
    assert list(SourcesConfig.model_validate(raw).enabled_routes) == ["b"]
    raw["fulltext"]["b"]["server"] = "nowhere"
    with pytest.raises(ValidationError, match="route 'b' names unknown server 'nowhere'"):
        SourcesConfig.model_validate(raw)


def test_repository_routes_load() -> None:
    config = SourcesConfig.load(Path(__file__).parents[3] / "config" / "sources.yaml")
    assert list(config.enabled_routes)[:3] == ["pmc_by_pmcid", "pmc_by_pmid", "arxiv"]
    assert config.fulltext["pmc_by_pmid"].arguments["source"] == {"kind": "pmid", "value": "{pmid}"}
    assert config.fulltext["pmc_by_pmid"].arguments["allow_browser_session"] is False
    # The server names the PDF after this value, and Windows forbids ":" in file names.
    assert ":" not in config.fulltext["semantic_scholar_oa"].arguments["paper_id"]
    assert config.fulltext["arxiv"].pdf_file == "{arxiv}.pdf"


def test_fixed_env_is_passed_to_stdio_servers_only() -> None:
    server = ServerConfig(command="x", fixed_env={"LIMIT": "200000"}, env={"MAIL": "CONTACT"})
    assert server_env(server, {"CONTACT": "a@b.org"}) == {"LIMIT": "200000", "MAIL": "a@b.org"}
    with pytest.raises(ValidationError, match="HTTP server"):
        ServerConfig(transport="streamable_http", url="https://x.example", fixed_env={"A": "1"})
    with pytest.raises(SourceConfigError):
        SourcesConfig.load(Path("missing.yaml"))


def test_fill_and_route_values(tmp_path: Path) -> None:
    values = route_values(PaperIds(doi="10.5555/x1", arxiv="2101.00001"), tmp_path)
    assert values == {"doi": "10.5555/x1", "arxiv": "2101.00001", "save_path": str(tmp_path)}
    template = {"source": {"kind": "doi", "value": "{doi}"}, "ids": ["{arxiv}"], "n": 3}
    assert fill(template, values) == {
        "source": {"kind": "doi", "value": "10.5555/x1"},
        "ids": ["2101.00001"],
        "n": 3,
    }


# --- reading recorded answers --------------------------------------------------------------


def test_result_text_from_recorded_answers(fixture_text: Callable[..., str]) -> None:
    pmc = recorded(fixture_text, "get_fulltext_pmcid.json")
    text = result_text(pmc, "content")
    assert text is not None
    assert text.startswith("### Section 1")
    assert len(text) > 2000
    assert result_text(recorded(fixture_text, "get_fulltext_doi_no_body.json"), "content") is None
    arxiv = result_text(recorded(fixture_text, "read_arxiv_paper.json"), None)
    assert arxiv is not None
    assert len(arxiv) > 2000
    assert result_text(recorded(fixture_text, "read_arxiv_paper_missing.json"), None) == ""
    assert result_text(CallToolResult(content=[], structuredContent={"x": 1}), None) is None


class RecordedSession:
    """Answers every tool call with one recorded result."""

    def __init__(self, result: CallToolResult) -> None:
        self.result = result
        self.arguments: list[dict[str, Any]] = []

    async def call_tool(self, tool: str, arguments: dict[str, Any], **_: Any) -> CallToolResult:
        self.arguments.append(arguments)
        return self.result


async def _no_sleep(_: float) -> None:
    return None


def mcp_route(session: RecordedSession, spec: RouteConfig, tmp_path: Path) -> McpRoute:
    limiter = RateLimiter(50, sleep=_no_sleep)
    return McpRoute("r", spec, session, tmp_path, limiter=limiter)  # type: ignore[arg-type]


async def test_route_returns_full_text(fixture_text: Callable[..., str], tmp_path: Path) -> None:
    session = RecordedSession(recorded(fixture_text, "get_fulltext_pmcid.json"))
    spec = route(
        tool="get_fulltext",
        needs=["pmcid"],
        arguments={"source": {"kind": "pmcid", "value": "{pmcid}"}, "output_format": "json"},
        text_path="content",
        min_chars=2000,
    )
    pmc = mcp_route(session, spec, tmp_path)
    assert not pmc.accepts(PaperIds(doi="10.5555/x1"))
    parsed = await pmc.fetch(PaperIds(pmcid="PMC4718703"))
    assert parsed.text.startswith("Section 1\n\nSynthetic paragraph")
    assert parsed.sections[0].title == "Section 1"
    assert session.arguments == [
        {"source": {"kind": "pmcid", "value": "PMC4718703"}, "output_format": "json"}
    ]


@pytest.mark.parametrize(
    ("fixture", "text_path", "message"),
    [
        (
            "get_fulltext_doi_no_body.json",
            "content",
            r"no full text \(0 characters\): no_body; .*HTTP 422",
        ),
        ("read_semantic_paper_no_pdf.json", None, r"\(\d+ characters\): Error: Could not find PDF"),
        ("read_semantic_paper_not_a_pdf.json", None, "does not contain a PDF header"),
        ("read_arxiv_paper_missing.json", None, "no full text"),
    ],
)
async def test_route_without_text_is_a_source_error(
    fixture_text: Callable[..., str],
    tmp_path: Path,
    fixture: str,
    text_path: str | None,
    message: str,
) -> None:
    session = RecordedSession(recorded(fixture_text, fixture))
    spec = route(text_path=text_path)
    with pytest.raises(SourceError, match=message):
        await mcp_route(session, spec, tmp_path).fetch(PaperIds(doi="10.5555/x1"))


def article(*extra: str) -> bytes:
    """A two-page PDF long enough to be a full text."""
    line = "An ordinary line of the article about the maintenance of turbines."
    return make_pdf([["1 Introduction", *[line] * 45], ["2 Methods", *[line] * 45, *extra]])


def answer(text: str) -> RecordedSession:
    return RecordedSession(CallToolResult(content=[], structuredContent={"result": text}))


@pytest.mark.parametrize("file", ["cs/0112017.pdf", "cs_0112017.pdf"])
async def test_saved_pdf_is_read_instead_of_the_answer(tmp_path: Path, file: str) -> None:
    (tmp_path / file).parent.mkdir(exist_ok=True)
    (tmp_path / file).write_bytes(article())
    spec = route(needs=["arxiv"], arguments={"id": "{arxiv}"}, pdf_file="{arxiv}.pdf")
    parsed = await mcp_route(answer("flat text"), spec, tmp_path).fetch(
        PaperIds(arxiv="cs/0112017")
    )
    assert [(s.title, parsed.page_at(s.start)) for s in parsed.sections] == [
        ("1 Introduction", 1),
        ("2 Methods", 2),
    ]


async def test_answer_is_used_without_a_readable_pdf(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    spec = route(pdf_file="{doi}.pdf")
    ids = PaperIds(doi="10.5555/x1")
    fetched = await mcp_route(answer(LONG_TEXT), spec, tmp_path).fetch(ids)
    assert fetched.page_starts == ()
    (tmp_path / "10.5555_x1.pdf").write_bytes(b"<html>")
    assert await mcp_route(answer(LONG_TEXT), spec, tmp_path).fetch(ids) == fetched
    assert "could not read the saved PDF: the response is not a PDF" in caplog.text


def test_saved_pdf_stays_in_the_folder(tmp_path: Path) -> None:
    folder = tmp_path / "fulltext"
    folder.mkdir()
    (tmp_path / "x.pdf").write_bytes(b"%PDF")
    assert saved_pdf("{doi}.pdf", {"doi": "../x"}, folder) is None
    assert saved_pdf("{doi}.pdf", {"doi": "x"}, tmp_path) == (tmp_path / "x.pdf").resolve()


async def test_an_abstract_with_a_long_reference_list_is_not_full_text(tmp_path: Path) -> None:
    text = "## Abstract\n\nShort words.\n\n## References\n\n" + "Smith 2020. " * 600
    with pytest.raises(SourceError, match=r"no full text \(\d\d characters\)"):
        await mcp_route(answer(text), route(), tmp_path).fetch(PaperIds(doi="10.5555/x1"))


async def test_unavailable_route() -> None:
    spec = route(doi_prefixes=["10.1016/"])
    unavailable = UnavailableRoute("r", spec, "server 'fake' has no tool 'read_fake'")
    assert unavailable.accepts(PaperIds(doi="10.1016/x")) is True
    with pytest.raises(SourceError, match="has no tool"):
        await unavailable.fetch(PaperIds(doi="10.1016/x"))


# --- routes in the pool --------------------------------------------------------------------


def text_server() -> FastMCP:
    server = FastMCP("fake")

    @server.tool()
    def read_fake(doi: str, save_path: str) -> str:
        return f"{doi} saved in {Path(save_path).name}: {LONG_TEXT}"

    return server


def opener() -> Callable[[str], AbstractAsyncContextManager[ClientSession]]:
    @asynccontextmanager
    async def open_session(server: str) -> AsyncIterator[ClientSession]:
        async with create_connected_server_and_client_session(text_server()) as session:
            yield session

    return open_session


async def test_pool_opens_routes_only_when_asked(tmp_path: Path) -> None:
    arguments = {"doi": "{doi}", "save_path": "{save_path}"}
    config = SourcesConfig.model_validate(
        {
            "servers": {
                "fake": {"command": "x"},
                "keyed": {"command": "y", "enabled_if_env": ["K"]},
            },
            "sources": {"s": {"server": "fake", "tool": "read_fake", "arguments": {}}},
            "fulltext": {
                "ok": {
                    "server": "fake",
                    "tool": "read_fake",
                    "needs": ["doi"],
                    "arguments": arguments,
                },
                "gone": {"server": "fake", "tool": "missing", "needs": ["doi"], "arguments": {}},
                "paid": {"server": "keyed", "tool": "t", "needs": ["doi"], "arguments": {}},
            },
        }
    )
    save_path = tmp_path / "fulltext"
    pool = McpSourcePool(
        config, kinds=FULLTEXT, save_path=save_path, environ={}, open_session=opener()
    )
    async with pool:
        assert pool.sources == {}
        assert list(pool.routes) == ["ok", "gone"]
        assert pool.skipped_routes == {"paid": "needs K in .env"}
        assert save_path.is_dir()
        parsed = await pool.routes["ok"].fetch(PaperIds(doi="10.5555/x1"))
        assert parsed.text.startswith("10.5555/x1 saved in fulltext: A full article")
        with pytest.raises(SourceError, match="has no tool 'missing'"):
            await pool.routes["gone"].fetch(PaperIds(doi="10.5555/x1"))
        assert pool.route_timeout("ok") == 150.0
    async with McpSourcePool(config, environ={}, open_session=opener()) as search_only:
        assert list(search_only.sources) == ["s"]
        assert search_only.routes == {}
