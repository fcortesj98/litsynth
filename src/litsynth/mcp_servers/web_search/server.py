"""A stdio MCP server for web search: ``litsynth-web``. One tool, ``tavily_search``.

Tavily's own MCP server returns its results as formatted text, which the generic parser cannot
read. This one calls Tavily's search API and returns the results as records (title, url,
content, published_date, score), which it can. It asks for ``published_date``, which Tavily
sends for general searches only on request, so that results have a year. Started only when
``TAVILY_API_KEY`` is set (``enabled_if_env`` in ``config/sources.yaml``); the key goes in a
header and is redacted from error messages.
"""

import os
from collections.abc import Mapping
from typing import Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from litsynth.core.errors import SourceError
from litsynth.core.settings import Settings
from litsynth.sources.config import SourceSettings
from litsynth.sources.http import SourceHttp, build_http_client

TAVILY_URL = "https://api.tavily.com/search"
#: Tavily returns at most this many results per search.
MAX_RESULTS = 20
_KEPT = ("title", "url", "content", "published_date", "score")


def build_server(http: SourceHttp, api_key: str | None) -> FastMCP:
    """The server; ``api_key`` is Tavily's key, if set."""
    server: FastMCP = FastMCP("litsynth-web")

    def redact(message: str) -> str:
        return message.replace(api_key, "***") if api_key else message

    @server.tool
    async def tavily_search(
        query: str, max_results: int = 10, start_date: str = ""
    ) -> list[dict[str, Any]]:
        """Web pages for ``query`` from Tavily; ``start_date`` (YYYY-MM-DD) limits by date."""
        if not api_key:
            raise ToolError("TAVILY_API_KEY is not set")
        body: dict[str, Any] = {
            "query": query,
            "max_results": max(1, min(max_results, MAX_RESULTS)),
            "search_depth": "basic",
            "topic": "general",
            "include_answer": False,
            "include_raw_content": False,
            # Off by default for topic "general": without it no result has a date (year).
            "include_published_date": True,
        }
        if start_date:
            body["start_date"] = start_date
        try:
            response = await http.request(
                "POST", TAVILY_URL, json=body, headers={"Authorization": f"Bearer {api_key}"}
            )
            results = response.json().get("results", [])
        except SourceError as error:
            raise ToolError(redact(error.detail)) from None
        except (ValueError, AttributeError) as error:
            raise ToolError(f"unreadable response from Tavily ({type(error).__name__})") from None
        return [
            {key: item[key] for key in _KEPT if item.get(key) is not None}
            for item in results
            if isinstance(item, dict) and item.get("url")
        ]

    return server


def main(environ: Mapping[str, str] = os.environ) -> None:
    settings = Settings(_env_file=None, contact_email=environ.get("LITSYNTH_CONTACT_EMAIL"))
    http = SourceHttp("tavily", build_http_client(settings), SourceSettings(rate_per_second=1))
    build_server(http, environ.get("TAVILY_API_KEY") or None).run(show_banner=False)
