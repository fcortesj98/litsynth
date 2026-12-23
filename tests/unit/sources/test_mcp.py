import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.server.fastmcp import FastMCP
from mcp.shared.exceptions import McpError
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import ErrorData

from litsynth.core.errors import SourceError
from litsynth.sources import (
    McpSource,
    McpSourcePool,
    RateLimiter,
    SourceConfig,
    SourceQuery,
    SourcesConfig,
    UnavailableSource,
)
from litsynth.sources.base import SEARCH, WEB, PoolKind
from litsynth.sources.calls import TRANSIENT_ERROR, error_summary
from litsynth.sources.mcp import load_environment, server_env

calls: list[tuple[str, dict[str, Any]]] = []


def fake_server() -> FastMCP:
    server = FastMCP("fake")

    @server.tool()
    def search_fake(query: str, max_results: int = 10, year: str | None = None) -> list[dict]:  # type: ignore[type-arg]
        calls.append(("search_fake", {"query": query, "max_results": max_results, "year": year}))
        return [
            {"paper_id": f"2101.0000{i}", "title": f"{query} {i}", "published_date": "2021-01-01"}
            for i in range(1, 6)
        ][:max_results]

    @server.tool()
    def search_wrapped(query: str, num: int = 10) -> dict:  # type: ignore[type-arg]
        calls.append(("search_wrapped", {"query": query, "num": num}))
        return {"meta": {"n": num}, "hits": {"items": [{"title": query}] * num}}

    @server.tool()
    def search_broken(query: str) -> list[dict]:  # type: ignore[type-arg]
        raise RuntimeError("upstream API returned HTTP 400")

    @server.tool()
    def search_flaky(query: str) -> list[dict]:  # type: ignore[type-arg]
        calls.append(("search_flaky", {"query": query}))
        if len(calls) < 3:
            raise RuntimeError("Semantic Scholar API request failed (rate_limited, HTTP 429)")
        return [{"title": query}]

    @server.tool()
    def search_text(query: str) -> str:
        return "nothing found"

    @server.tool()
    async def search_slow(query: str) -> list[dict]:  # type: ignore[type-arg]
        await asyncio.sleep(5)
        return []  # pragma: no cover

    @server.tool()
    def download_scihub(doi: str) -> str:  # pragma: no cover - must never be called
        calls.append(("download_scihub", {"doi": doi}))
        return "pdf"

    return server


@pytest.fixture(autouse=True)
def _reset_calls() -> None:
    calls.clear()


def opener(
    fail: set[str] = frozenset(),
) -> Callable[[str], AbstractAsyncContextManager[ClientSession]]:  # type: ignore[assignment]
    @asynccontextmanager
    async def open_session(server: str) -> AsyncIterator[ClientSession]:
        if server in fail:
            raise ConnectionError("cannot start")
        async with create_connected_server_and_client_session(fake_server()) as session:
            yield session

    return open_session


def config(**sources: dict[str, Any]) -> SourcesConfig:
    return SourcesConfig.model_validate(
        {
            "servers": {"fake": {"command": "x"}, "other": {"command": "y"}},
            "sources": {
                name: {"server": "fake", "arguments": {"query": "{text}"}, **spec}
                for name, spec in sources.items()
            },
        }
    )


async def _no_sleep(_: float) -> None:
    return None


async def test_pool_searches_and_parses() -> None:
    spec = {
        "tool": "search_fake",
        "arguments": {"query": "{text}", "max_results": "{limit}", "year": "{since_year}-"},
        "id_type": "arxiv",
    }
    async with McpSourcePool(config(fake=spec), environ={}, open_session=opener()) as pool:
        source = pool.sources["fake"]
        papers = await source.search(SourceQuery(text="rag", limit=2))
        dated = await source.search(SourceQuery(text="rag", since=date(2020, 1, 1), limit=9))
    assert [p.key for p in papers] == ["arxiv:2101.00001", "arxiv:2101.00002"]
    assert papers[0].sources == frozenset({"fake"})
    assert len(dated) == 5
    assert calls == [
        ("search_fake", {"query": "rag", "max_results": 2, "year": None}),
        ("search_fake", {"query": "rag", "max_results": 9, "year": "2020-"}),
    ]


async def test_dated_arguments_apply_only_to_searches_with_a_date() -> None:
    spec = {
        "tool": "search_fake",
        "arguments": {"query": "{text}", "max_results": "{limit}"},
        "dated_arguments": {"query": "({text}) AND DATE:[{since} TO 3000-12-31]"},
    }
    async with McpSourcePool(config(fake=spec), environ={}, open_session=opener()) as pool:
        await pool.sources["fake"].search(SourceQuery(text="rag", limit=2))
        dated = SourceQuery(text="rag", since=date(2023, 1, 1), limit=2)
        await pool.sources["fake"].search(dated)
    assert [arguments["query"] for _, arguments in calls] == [
        "rag",
        "(rag) AND DATE:[2023-01-01 TO 3000-12-31]",
    ]
    assert calls[1][1]["max_results"] == 2


async def test_results_path_and_max_limit() -> None:
    spec = {
        "tool": "search_wrapped",
        "arguments": {"query": "{text}", "num": "{limit}"},
        "results_path": "hits.items",
        "max_limit": 3,
    }
    async with McpSourcePool(config(w=spec), environ={}, open_session=opener()) as pool:
        papers = await pool.sources["w"].search(SourceQuery(text="rag", limit=50))
    assert len(papers) == 3
    assert calls == [("search_wrapped", {"query": "rag", "num": 3})]


async def test_sources_needing_unset_variables_are_skipped() -> None:
    cfg = SourcesConfig.model_validate(
        {
            "servers": {
                "fake": {"command": "x"},
                "paid": {
                    "transport": "streamable_http",
                    "url": "https://paid.example/mcp",
                    "headers": {"Authorization": "Bearer ${PAID_KEY}"},
                    "enabled_if_env": ["PAID_KEY"],
                },
            },
            "sources": {
                "free": {"server": "fake", "tool": "search_fake", "arguments": {"query": "{text}"}},
                "paid": {"server": "paid", "tool": "search", "arguments": {"q": "{text}"}},
            },
        }
    )
    async with McpSourcePool(cfg, environ={}, open_session=opener()) as pool:
        assert list(pool.sources) == ["free"]
        assert pool.skipped == {"paid": "needs PAID_KEY in .env"}
    with_key = McpSourcePool(cfg, environ={"PAID_KEY": "k3y"})
    connection = with_key._open_session.__self__.connections["paid"]  # type: ignore[attr-defined]
    assert connection == {
        "transport": "streamable_http",
        "url": "https://paid.example/mcp",
        "headers": {"Authorization": "Bearer k3y"},
    }


async def test_concurrent_searches_share_one_session() -> None:
    spec = {"tool": "search_fake", "rate_per_second": 50}
    async with McpSourcePool(config(a=spec, b=spec), environ={}, open_session=opener()) as pool:
        results = await asyncio.gather(
            *(s.search(SourceQuery(text=n)) for n, s in pool.sources.items())
        )
    assert [len(r) for r in results] == [5, 5]


@pytest.mark.parametrize(
    ("tool", "message"),
    [
        ("search_broken", "HTTP 400"),
        ("search_text", "no list of records"),
        ("search_missing", "has no tool 'search_missing'"),
    ],
)
async def test_tool_failures_are_source_errors(tool: str, message: str) -> None:
    async with McpSourcePool(config(s={"tool": tool}), environ={}, open_session=opener()) as pool:
        with pytest.raises(SourceError, match=message):
            await pool.sources["s"].search(SourceQuery(text="rag"))
    assert not any(name == "download_scihub" for name, _ in calls)


async def test_a_server_that_fails_only_fails_its_sources() -> None:
    cfg = SourcesConfig.model_validate(
        {
            "servers": {"fake": {"command": "x"}, "down": {"command": "y"}},
            "sources": {
                "up": {"server": "fake", "tool": "search_fake", "arguments": {"query": "{text}"}},
                "dead": {"server": "down", "tool": "search", "arguments": {"query": "{text}"}},
            },
        }
    )
    async with McpSourcePool(
        cfg, environ={}, open_session=opener(fail=frozenset({"down"}))
    ) as pool:
        assert isinstance(pool.sources["dead"], UnavailableSource)
        with pytest.raises(SourceError, match="could not start"):
            await pool.sources["dead"].search(SourceQuery(text="rag"))
        assert len(await pool.sources["up"].search(SourceQuery(text="rag"))) == 5


async def test_timeouts_are_retried_then_reported() -> None:
    spec = SourceConfig.model_validate(
        {
            "server": "fake",
            "tool": "search_slow",
            "arguments": {"query": "{text}"},
            "timeout_seconds": 0.05,
            "max_retries": 1,
        }
    )
    sleeps: list[float] = []

    async def record_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async with create_connected_server_and_client_session(fake_server()) as session:
        source = McpSource(
            "slow",
            spec,
            session,
            limiter=RateLimiter(50, sleep=_no_sleep),
            sleep=record_sleep,
            jitter=lambda: 0.5,
        )
        with pytest.raises(SourceError, match=r"timed out, after 2 attempt\(s\)"):
            await source.search(SourceQuery(text="rag"))
    assert sleeps == [1.0]


async def test_rate_limit_errors_are_retried() -> None:
    sleeps: list[float] = []

    async def record_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async with create_connected_server_and_client_session(fake_server()) as session:
        spec = SourceConfig.model_validate(
            {"server": "fake", "tool": "search_flaky", "arguments": {"query": "{text}"}}
        )
        limiter = RateLimiter(50, sleep=_no_sleep)
        flaky = McpSource(
            "s", spec, session, limiter=limiter, sleep=record_sleep, jitter=lambda: 0.5
        )
        assert [p.title for p in await flaky.search(SourceQuery(text="rag"))] == ["rag"]
        assert sleeps == [1.0, 2.0]
        calls.clear()
        once = spec.model_copy(update={"max_retries": 0})
        with pytest.raises(SourceError, match=r"HTTP 429\), after 1 attempt"):
            await McpSource("s", once, session, limiter=limiter).search(SourceQuery(text="x"))


async def test_invalid_arguments_are_source_errors() -> None:
    spec = SourceConfig.model_validate(
        {"server": "fake", "tool": "search_fake", "arguments": {"query": 3}}
    )
    async with create_connected_server_and_client_session(fake_server()) as session:
        source = McpSource("bad", spec, session)
        with pytest.raises(SourceError):
            await source.search(SourceQuery(text="rag"))


class RefusingSession:
    async def call_tool(self, *args: Any, **kwargs: Any) -> Any:
        raise McpError(ErrorData(code=-32601, message="Method not found"))


async def test_protocol_errors_are_source_errors_without_retry() -> None:
    spec = SourceConfig.model_validate(
        {"server": "fake", "tool": "search_fake", "arguments": {"query": "{text}"}}
    )
    source = McpSource("s", spec, RefusingSession(), sleep=_no_sleep)  # type: ignore[arg-type]
    with pytest.raises(SourceError, match="MCP error: Method not found"):
        await source.search(SourceQuery(text="rag"))


def test_server_env_passes_only_what_is_set() -> None:
    cfg = SourcesConfig.load(Path(__file__).parents[3] / "config" / "sources.yaml")
    environ = {
        "HTTPS_PROXY": "http://proxy.example:8080",
        "UV_INDEX_URL": "https://mirror.example/simple",
        "LITSYNTH_CONTACT_EMAIL": "team@example.org",
        "OPENALEX_API_KEY": "",
        "SECRET_UNRELATED": "x",
    }
    assert server_env(cfg.servers["paper_search"], environ) == {
        "HTTPS_PROXY": "http://proxy.example:8080",
        "UV_INDEX_URL": "https://mirror.example/simple",
        "PAPER_SEARCH_MCP_OPENALEX_EMAIL": "team@example.org",
        "COLUMNS": "1000",
    }


def test_load_environment_merges_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("FROM_FILE=1\nEMPTY=\nOVERRIDDEN=file\n", encoding="utf-8")
    monkeypatch.setenv("OVERRIDDEN", "process")
    values = load_environment(env_file)
    assert values["FROM_FILE"] == "1"
    assert values["OVERRIDDEN"] == "process"
    assert "EMPTY" not in values
    assert "FROM_FILE" not in load_environment(None)
    assert "FROM_FILE" not in load_environment(tmp_path / "missing.env")


def test_default_opener_uses_stdio_with_the_server_env() -> None:
    cfg = SourcesConfig.load(Path(__file__).parents[3] / "config" / "sources.yaml")
    pool = McpSourcePool(cfg, environ={"HTTPS_PROXY": "http://proxy.example:8080"})
    client = pool._open_session.__self__  # type: ignore[attr-defined]
    connection = client.connections["paper_search"]
    assert connection["transport"] == "stdio"
    assert connection["command"] == "uvx"
    assert connection["env"] == {"HTTPS_PROXY": "http://proxy.example:8080", "COLUMNS": "1000"}
    assert McpSourcePool(cfg).environ is not None


def test_total_timeout_and_max_queries_per_source() -> None:
    pool = McpSourcePool(
        config(
            a={"tool": "search_fake"},
            b={"tool": "search_fake", "total_timeout_seconds": 20, "max_queries": 1},
        ),
        environ={},
    )
    assert (pool.total_timeout("a"), pool.total_timeout("b")) == (90.0, 20.0)
    assert (pool.max_queries("a"), pool.max_queries("b")) == (None, 1)


@pytest.mark.parametrize(
    ("text", "transient"),
    [
        ("Upstream request failed (HTTP 503)", True),
        ("HTTP 429", True),
        ("502 Bad Gateway", True),
        ("Service Unavailable", True),
        ("request timed out", True),
        ("HTTP 400: bad query", False),
        ("found 4290 records", False),
    ],
)
def test_transient_errors(text: str, transient: bool) -> None:
    assert bool(TRANSIENT_ERROR.search(text)) is transient


@pytest.mark.parametrize(
    ("text", "summary"),
    [
        (
            '{"articles": [], "source_counts": [{"source": "europe_pmc", "returned": 0,'
            ' "error": "Upstream request failed (HTTP 503)"}], "warnings": ["europe_pmc failed"]}',
            "Upstream request failed (HTTP 503); europe_pmc failed",
        ),
        ('{"articles": [], "count": 0}', '{"articles": [], "count": 0}'),
        ("plain text error", "plain text error"),
    ],
)
def test_error_summary(text: str, summary: str) -> None:
    assert error_summary(text) == summary


async def test_servers_that_fail_while_stopping_do_not_fail_the_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    @asynccontextmanager
    async def open_session(server: str) -> AsyncIterator[ClientSession]:
        async with create_connected_server_and_client_session(fake_server()) as session:
            yield session
        raise ExceptionGroup("unhandled errors in a TaskGroup", [RuntimeError("broken stream")])

    pool = McpSourcePool(config(a={"tool": "search_fake"}), environ={}, open_session=open_session)
    async with pool:
        assert await pool.sources["a"].search(SourceQuery(text="rag"))
    assert "did not stop cleanly" in caplog.text


def web_config() -> SourcesConfig:
    spec = {"server": "fake", "tool": "search_fake", "arguments": {"query": "{text}"}}
    return SourcesConfig.model_validate(
        {
            "servers": {"fake": {"command": "x"}},
            "sources": {"scholarly": spec},
            "web": {"page": {**spec, "total_timeout_seconds": 30, "max_queries": 2}},
        }
    )


@pytest.mark.parametrize(
    ("kinds", "opened"),
    [(SEARCH, ["scholarly"]), (WEB, ["page"]), ((*SEARCH, *WEB), ["scholarly", "page"])],
)
async def test_web_sources_open_only_for_the_web_kind(
    kinds: tuple[PoolKind, ...], opened: list[str]
) -> None:
    async with McpSourcePool(web_config(), kinds=kinds, environ={}, open_session=opener()) as pool:
        assert list(pool.sources) == opened
        assert (pool.total_timeout("page"), pool.max_queries("page")) == (30.0, 2)
