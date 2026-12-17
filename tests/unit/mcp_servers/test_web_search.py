"""The ``litsynth-web`` server through FastMCP's in-memory client; Tavily mocked with respx."""

import json
import runpy
from collections.abc import Mapping
from typing import Any

import pytest
import respx
from fastmcp import Client, FastMCP

import litsynth.mcp_servers.web_search.server as server_module
from litsynth.core.settings import Settings
from litsynth.mcp_servers.web_search import build_server, main
from litsynth.mcp_servers.web_search.server import TAVILY_URL
from litsynth.sources.config import SourceSettings
from litsynth.sources.http import SourceHttp, build_http_client

KEY = "fake-key"
ANSWER = {
    "query": "q",
    "results": [
        {
            "title": "A white paper",
            "url": "https://example.org/a",
            "content": "Snippet A.",
            "score": 0.9,
            "raw_content": None,
            "favicon": "https://example.org/favicon.ico",
        },
        {"title": "No URL", "content": "dropped"},
        "not a record",
        {"title": "B", "url": "https://example.org/b", "published_date": "2024-03-05"},
    ],
}


async def no_sleep(seconds: float) -> None:
    return None


def server_with(key: str | None) -> FastMCP:
    http = SourceHttp(
        "tavily",
        build_http_client(Settings(_env_file=None)),
        SourceSettings(rate_per_second=50, max_retries=1),
        sleep=no_sleep,
        jitter=lambda: 0.0,
    )
    return build_server(http, key)


async def call(server: FastMCP, **arguments: Any) -> tuple[bool, Any]:
    async with Client(server) as client:
        result = await client.call_tool("tavily_search", arguments, raise_on_error=False)
    if result.is_error:
        return True, result.content[0].text  # type: ignore[union-attr]
    return False, result.structured_content


@respx.mock
async def test_results_as_records() -> None:
    route = respx.post(TAVILY_URL).respond(200, json=ANSWER)
    is_error, data = await call(
        server_with(KEY), query="rag maintenance report", max_results=50, start_date="2023-01-01"
    )
    assert not is_error
    assert data == {
        "result": [
            {
                "title": "A white paper",
                "url": "https://example.org/a",
                "content": "Snippet A.",
                "score": 0.9,
            },
            {"title": "B", "url": "https://example.org/b", "published_date": "2024-03-05"},
        ]
    }
    request = route.calls.last.request
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert json.loads(request.content) == {
        "query": "rag maintenance report",
        "max_results": 20,
        "search_depth": "basic",
        "topic": "general",
        "include_answer": False,
        "include_raw_content": False,
        "include_published_date": True,
        "start_date": "2023-01-01",
    }


@respx.mock
async def test_no_date_and_default_count() -> None:
    route = respx.post(TAVILY_URL).respond(200, json={"results": []})
    assert await call(server_with(KEY), query="q") == (False, {"result": []})
    body = json.loads(route.calls.last.request.content)
    assert body["max_results"] == 10
    assert "start_date" not in body


@respx.mock
async def test_errors_are_short_and_redacted() -> None:
    respx.post(TAVILY_URL).respond(400, text=f"invalid key {KEY}")
    assert await call(server_with(KEY), query="q") == (True, "HTTP 400: invalid key ***")


@respx.mock
async def test_unreadable_response() -> None:
    respx.post(TAVILY_URL).respond(200, text="<html>")
    assert await call(server_with(KEY), query="q") == (
        True,
        "unreadable response from Tavily (JSONDecodeError)",
    )


async def test_missing_key() -> None:
    assert await call(server_with(None), query="q") == (True, "TAVILY_API_KEY is not set")


def test_main_passes_the_key_and_contact(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[tuple[SourceHttp, str | None]] = []

    def build(http: SourceHttp, key: str | None) -> FastMCP:
        built.append((http, key))
        return FastMCP("fake")

    monkeypatch.setattr(server_module, "build_server", build)
    monkeypatch.setattr(FastMCP, "run", lambda self, show_banner=None: None)
    environ: Mapping[str, str] = {"TAVILY_API_KEY": KEY, "LITSYNTH_CONTACT_EMAIL": "me@example.org"}
    main(environ)
    main({"TAVILY_API_KEY": ""})
    (http, key), (_, no_key) = built
    assert key == KEY
    assert no_key is None
    assert "mailto:me@example.org" in http.client.headers["User-Agent"]


def test_module_runs_main(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[str] = []
    monkeypatch.setattr(FastMCP, "run", lambda self, show_banner=None: started.append(self.name))
    runpy.run_module("litsynth.mcp_servers.web_search", run_name="__main__")
    assert started == ["litsynth-web"]
