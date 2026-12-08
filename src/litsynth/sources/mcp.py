"""Sources backed by MCP servers: one `McpSource` per search tool listed in ``sources.yaml``.

`McpSourcePool` starts each needed server once (stdio, through ``langchain-mcp-adapters``),
checks that each configured tool exists, and builds the sources. A server that fails to start
only fails its own sources. Denied tools (`litsynth.sources.safety`) are never called.
"""

import asyncio
import json
import logging
import os
import random
import re
from collections.abc import Callable, Mapping
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from datetime import timedelta
from pathlib import Path
from types import TracebackType
from typing import Self

import httpx
from dotenv import dotenv_values
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import Connection
from mcp import ClientSession
from mcp.shared.exceptions import McpError
from mcp.types import TextContent

from litsynth.core.errors import SourceError
from litsynth.core.models import Paper
from litsynth.sources.base import Source, SourceQuery
from litsynth.sources.config import ServerConfig, SourceConfig, SourcesConfig, expand
from litsynth.sources.http import MAX_BACKOFF_SECONDS, RateLimiter, Sleep
from litsynth.sources.parsing import ToolResultError, extract_records, parse_records
from litsynth.sources.safety import is_denied
from litsynth.sources.templates import render

logger = logging.getLogger(__name__)

#: Variables passed to every server when set: proxies, and uv settings so ``uvx`` finds packages.
PASSTHROUGH = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy")
PASSTHROUGH_PREFIXES = ("UV_",)

#: Tool errors worth retrying: upstream rate limits and timeouts, as servers report them.
TRANSIENT_ERROR = re.compile(
    r"\b(?:429|502|503|504)\b|rate.?limit|too many requests|service unavailable|timed? ?out",
    re.IGNORECASE,
)
#: Keys whose string values explain an error in a JSON error body.
_ERROR_KEYS = re.compile(r"error|message|detail|warning|reason", re.IGNORECASE)

SessionOpener = Callable[[str], AbstractAsyncContextManager[ClientSession]]


def load_environment(env_file: Path | None = Path(".env")) -> dict[str, str]:
    """Our variables: ``.env`` overridden by the process environment, empty values dropped."""
    values: dict[str, str] = {}
    if env_file is not None and env_file.is_file():
        values.update({k: v for k, v in dotenv_values(env_file).items() if v})
    values.update({k: v for k, v in os.environ.items() if v})
    return values


def server_env(server: ServerConfig, environ: Mapping[str, str]) -> dict[str, str]:
    """The extra environment for ``server``: passthrough variables and its mapped variables."""
    env = {
        name: value
        for name, value in environ.items()
        if name in PASSTHROUGH or name.startswith(PASSTHROUGH_PREFIXES)
    }
    for target, ours in server.env.items():
        if environ.get(ours):
            env[target] = environ[ours]
    return env


def _error_text(content: list[object]) -> str:
    text = " ".join(c.text for c in content if isinstance(c, TextContent))
    return " ".join(text.split()) or "the tool reported an error"


def _error_summary(text: str) -> str:
    """The messages of a JSON error body (e.g. ``{"warnings": ["HTTP 503"]}``), else ``text``."""
    try:
        body = json.loads(text)
    except ValueError:
        return text
    messages: list[str] = []

    def walk(value: object, explains: bool) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                walk(item, explains or bool(_ERROR_KEYS.search(str(key))))
        elif isinstance(value, list):
            for item in value:
                walk(item, explains)
        elif explains and isinstance(value, str) and value and value not in messages:
            messages.append(value)

    walk(body, False)
    return "; ".join(messages) or text


class McpSource:
    """A source backed by one tool of an MCP server session."""

    def __init__(
        self,
        name: str,
        config: SourceConfig,
        session: ClientSession,
        *,
        limiter: RateLimiter | None = None,
        sleep: Sleep = asyncio.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self.name = name
        self.config = config
        self.session = session
        self.limiter = limiter or RateLimiter(config.rate_per_second, sleep=sleep)
        self._sleep = sleep
        self._jitter = jitter

    async def search(self, query: SourceQuery) -> list[Paper]:
        if is_denied(self.config.tool):  # pragma: no cover - the config already refuses it
            raise SourceError(self.name, f"tool {self.config.tool!r} is denied")
        if self.config.max_limit is not None and query.limit > self.config.max_limit:
            query = query.model_copy(update={"limit": self.config.max_limit})
        arguments = render(self.config.arguments, query)
        timeout = timedelta(seconds=self.config.timeout_seconds)
        attempts = self.config.max_retries + 1
        for attempt in range(attempts):
            await self.limiter.wait()
            try:
                result = await self.session.call_tool(
                    self.config.tool, arguments, read_timeout_seconds=timeout
                )
            except McpError as error:
                if error.error.code != httpx.codes.REQUEST_TIMEOUT:
                    raise SourceError(self.name, f"MCP error: {error.error.message}") from error
                problem = "timed out"
            else:
                if not result.isError:
                    break
                text = _error_text(list(result.content))
                problem = _error_summary(text)[:300]
                if not TRANSIENT_ERROR.search(text):
                    raise SourceError(self.name, problem)
            if attempt + 1 == attempts:
                raise SourceError(self.name, f"{problem}, after {attempts} attempt(s)")
            await self._sleep(min(2.0**attempt * (0.5 + self._jitter()), MAX_BACKOFF_SECONDS))
        else:  # pragma: no cover - every path through the loop breaks, raises or continues
            raise AssertionError("unreachable")
        try:
            records = extract_records(result, self.config.results_path)
        except ToolResultError as error:
            raise SourceError(self.name, str(error)) from error
        return parse_records(
            records[: query.limit],
            source=self.name,
            id_type=self.config.id_type,
            fields=self.config.fields,
        )


class UnavailableSource:
    """A configured source that cannot be searched; every search raises `SourceError`."""

    def __init__(self, name: str, reason: str) -> None:
        self.name = name
        self.reason = reason

    async def search(self, query: SourceQuery) -> list[Paper]:
        raise SourceError(self.name, self.reason)


class McpSourcePool:
    """Starts the servers the enabled sources need and builds those sources.

    Use as ``async with McpSourcePool(config) as pool: ... pool.sources ...``; the servers stop
    on exit. ``open_session`` replaces the stdio launcher in tests.
    """

    def __init__(
        self,
        config: SourcesConfig,
        *,
        environ: Mapping[str, str] | None = None,
        open_session: SessionOpener | None = None,
    ) -> None:
        self.config = config
        self.environ = load_environment() if environ is None else dict(environ)
        self._open_session = open_session or self._default_opener()
        self._stack = AsyncExitStack()
        self.sources: dict[str, Source] = {}
        #: Sources left out because their server needs variables that are not set.
        self.skipped: dict[str, str] = {}
        self._sessions: dict[str, ClientSession] = {}

    def _connection(self, server: ServerConfig) -> Connection:
        if server.transport == "streamable_http":
            headers = {key: expand(value, self.environ) for key, value in server.headers.items()}
            url = server.url or ""  # ServerConfig requires it for HTTP
            return {"transport": "streamable_http", "url": url, "headers": headers}
        return {
            "transport": "stdio",
            "command": server.command or "",  # ServerConfig requires it for stdio
            "args": list(server.args),
            "env": server_env(server, self.environ),
        }

    def _default_opener(self) -> SessionOpener:
        client = MultiServerMCPClient(
            {name: self._connection(server) for name, server in self.config.servers.items()}
        )
        return client.session

    def total_timeout(self, name: str) -> float:
        """Longest one search of source ``name`` may take, retries included."""
        return self.config.sources[name].total_timeout_seconds

    async def __aenter__(self) -> Self:
        enabled = {}
        for name, source in self.config.enabled.items():
            missing = self.config.servers[source.server].missing_env(self.environ)
            if missing:
                self.skipped[name] = f"needs {', '.join(missing)} in .env"
                logger.info("source %r skipped: %s", name, self.skipped[name])
            else:
                enabled[name] = source
        tools: dict[str, set[str]] = {}
        failures: dict[str, str] = {}
        for server in sorted({source.server for source in enabled.values()}):
            try:
                session = await self._stack.enter_async_context(self._open_session(server))
                listed = await session.list_tools()
            except Exception as error:  # a server can fail in many ways; keep the others
                logger.warning("MCP server %r could not start: %s", server, error)
                failures[server] = f"MCP server {server!r} could not start ({type(error).__name__})"
                continue
            tools[server] = {tool.name for tool in listed.tools}
            self._sessions[server] = session
        for name, source in enabled.items():
            if source.server in failures:
                self.sources[name] = UnavailableSource(name, failures[source.server])
            elif source.tool not in tools[source.server]:
                reason = f"server {source.server!r} has no tool {source.tool!r}"
                self.sources[name] = UnavailableSource(name, reason)
            else:
                self.sources[name] = McpSource(name, source, self._sessions[source.server])
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self._stack.aclose()
