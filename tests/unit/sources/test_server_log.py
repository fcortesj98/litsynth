"""Errors that a server only logs: found in its stderr, retried and reported."""

import logging
import re
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import StdioServerParameters
from mcp.types import CallToolResult, TextContent

from litsynth.core.errors import SourceError
from litsynth.sources import McpSource, McpSourcePool, RateLimiter, SourceQuery, SourcesConfig
from litsynth.sources.server_log import ServerLog, WatchedSession, find_error

SHIPPED = SourcesConfig.load(Path(__file__).parents[3] / "config" / "sources.yaml")
LOG_429 = "ERROR    OpenAlex search failed with status 429      openalex.py:200\n"
QUERY = SourceQuery(text="rag")

#: A stdio server that, like paper-search-mcp, logs a failure and returns an empty list.
SERVER = """
import sys
from mcp.server.fastmcp import FastMCP

server = FastMCP("noisy")

@server.tool()
def search(query: str) -> list[dict]:
    if query == "limited":
        print("ERROR  Search failed with status 429   noisy.py:9", file=sys.stderr, flush=True)
    return [{"title": query}] if query == "found" else []

server.run()
"""


class FakeLog(ServerLog):
    """A log in a plain file, without a server."""

    def __init__(self, path: Path) -> None:
        super().__init__("fake")
        path.touch()
        self._path = path

    def write(self, text: str) -> None:
        assert self._path is not None
        with self._path.open("a", encoding="utf-8") as file:
            file.write(text)


class ScriptedSession:
    """Answers each call with the next (log text, result), writing the text to the log."""

    def __init__(self, log: FakeLog, *answers: tuple[str, CallToolResult]) -> None:
        self.log = log
        self.answers = list(answers)

    async def call_tool(self, *args: Any, **kwargs: Any) -> CallToolResult:
        text, result = self.answers.pop(0)
        self.log.write(text)
        return result


def records(*titles: str) -> CallToolResult:
    return CallToolResult(
        content=[], structuredContent={"result": [{"title": title} for title in titles]}
    )


def openalex(session: ScriptedSession, sleeps: list[float]) -> McpSource:
    """The shipped OpenAlex source on ``session``, recording its retry delays."""

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def no_sleep(_: float) -> None:
        return None

    config = SHIPPED.sources["openalex"]
    assert config.error_log is not None
    return McpSource(
        "openalex",
        config,
        WatchedSession(session, session.log, config.error_log),
        limiter=RateLimiter(50, sleep=no_sleep),
        sleep=sleep,
        jitter=lambda: 0.5,
    )


@pytest.fixture
def log(tmp_path: Path) -> FakeLog:
    return FakeLog(tmp_path / "stderr.log")


async def test_a_logged_rate_limit_is_retried(log: FakeLog) -> None:
    sleeps: list[float] = []
    session = ScriptedSession(log, (LOG_429, records()), ("", records("A paper")))
    papers = await openalex(session, sleeps).search(QUERY)
    assert [p.title for p in papers] == ["A paper"]
    assert sleeps == [1.0]


async def test_a_lasting_rate_limit_is_reported(log: FakeLog) -> None:
    sleeps: list[float] = []
    session = ScriptedSession(log, *[(LOG_429, records())] * 4)
    with pytest.raises(SourceError) as caught:
        await openalex(session, sleeps).search(QUERY)
    assert caught.value.detail == "OpenAlex search failed with status 429, after 4 attempt(s)"
    assert len(sleeps) == 3


async def test_other_logged_errors_are_reported_without_retry(log: FakeLog) -> None:
    sleeps: list[float] = []
    session = ScriptedSession(log, ("ERROR OpenAlex search failed with status 400\n", records()))
    with pytest.raises(SourceError, match="status 400"):
        await openalex(session, sleeps).search(QUERY)
    assert sleeps == []


async def test_empty_answers_without_a_new_error_of_this_source_stay_empty(log: FakeLog) -> None:
    log.write(LOG_429)  # an earlier call
    session = ScriptedSession(log, ("ERROR HAL search failed: 429\n", records()))
    assert await openalex(session, []).search(QUERY) == []


async def test_answers_with_records_or_errors_are_not_checked(log: FakeLog) -> None:
    refused = CallToolResult(content=[TextContent(type="text", text="HTTP 400")], isError=True)
    text = CallToolResult(content=[TextContent(type="text", text="hello")])
    session = ScriptedSession(log, (LOG_429, records("Kept")), (LOG_429, refused), (LOG_429, text))
    source = openalex(session, [])
    assert [p.title for p in await source.search(QUERY)] == ["Kept"]
    with pytest.raises(SourceError, match="HTTP 400"):
        await source.search(QUERY)
    with pytest.raises(SourceError, match="no list of records"):
        await source.search(QUERY)


@pytest.mark.parametrize(
    ("source", "line", "problem"),
    [
        (
            "openalex",
            "ERROR OpenAlex search error: Read timed out. (read timeout=30) openalex.py:215",
            "OpenAlex search error: Read timed out. (read timeout=30)",
        ),
        (
            "crossref",
            "ERROR Error searching CrossRef: 429 Client Error: Too Many Requests for url: "
            "https://api.crossref.org/works?query=x&rows=10 crossref.py:98",
            "Error searching CrossRef: 429 Client Error: Too Many Requests",
        ),
        (
            "europe_pmc",
            "ERROR Europe PMC search request error: 503 Server Error: Service Unavailable for "
            "url: https://www.ebi.ac.uk/europepmc?query=x europepmc.py:99",
            "Europe PMC search request error: 503 Server Error: Service Unavailable",
        ),
        ("europe_pmc", "INFO Europe PMC search returned 0 papers for query: x", None),
        ("crossref", "WARNING Rate limited by CrossRef API, waiting 2 seconds...", None),
        (
            "hal",
            "ERROR HAL search failed: HTTPSConnectionPool(host='h', port=443): Max retries "
            "exceeded with url: /search/?q=429 (Caused by X) hal.py:110",
            "HAL search failed: HTTPSConnectionPool(host='h', port=443): Max retries "
            "exceeded (Caused by X)",
        ),
        (
            "semantic_scholar",
            "ERROR Semantic Scholar search error: Expecting value: line 1 semantic.py:390",
            "Semantic Scholar search error: Expecting value: line 1",
        ),
        ("semantic_scholar", "ERROR Semantic Scholar search error: 'data' semantic.py:390", None),
    ],
)
def test_shipped_patterns_match_the_pinned_server(
    source: str, line: str, problem: str | None
) -> None:
    pattern = SHIPPED.sources[source].error_log
    assert pattern is not None
    assert find_error([line, "INFO Processing request"], re.compile(pattern)) == problem


def test_only_arxiv_hides_errors_without_a_trace() -> None:
    pool = McpSourcePool(SHIPPED, environ={})
    assert [name for name in SHIPPED.sources if pool.hides_errors(name)] == ["arxiv"]


async def test_pool_reads_the_stderr_of_a_real_server(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    script = tmp_path / "noisy.py"
    script.write_text(SERVER, encoding="utf-8")
    spec = {"server": "noisy", "tool": "search", "arguments": {"query": "{text}"}}
    config = SourcesConfig.model_validate(
        {
            "servers": {"noisy": {"command": sys.executable, "args": [str(script)]}},
            "sources": {
                "watched": {**spec, "error_log": "Search failed", "max_retries": 0},
                "plain": spec,
            },
        }
    )
    caplog.set_level(logging.DEBUG, logger="litsynth.sources.server_log")
    async with McpSourcePool(config, environ={}) as pool:
        watched = pool.sources["watched"]
        with pytest.raises(SourceError, match="Search failed with status 429, after 1 attempt"):
            await watched.search(SourceQuery(text="limited"))
        assert await watched.search(SourceQuery(text="nothing")) == []
        assert [p.title for p in await watched.search(SourceQuery(text="found"))] == ["found"]
        assert await pool.sources["plain"].search(SourceQuery(text="limited")) == []
    assert "noisy: ERROR Search failed with status 429 noisy.py:9" in caplog.messages
    log = pool._logs["noisy"]
    assert (log.size(), log.lines()) == (0, [])


async def test_a_server_that_cannot_start_shows_its_log(caplog: pytest.LogCaptureFixture) -> None:
    code = "import sys; sys.exit('no such package')"
    log = ServerLog("broken")
    with pytest.raises(Exception):  # noqa: B017, PT011 - whatever the MCP client raises
        async with log.session(StdioServerParameters(command=sys.executable, args=["-c", code])):
            pass  # pragma: no cover
    assert ("litsynth.sources.server_log", logging.WARNING, "broken: no such package") in (
        caplog.record_tuples
    )
