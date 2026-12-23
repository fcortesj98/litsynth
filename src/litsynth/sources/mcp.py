"""Sources and full-text routes backed by MCP servers, as listed in ``sources.yaml``.

`McpSourcePool` starts each needed server once (stdio, through ``langchain-mcp-adapters``),
checks that each configured tool exists, and builds the sources. A server that fails to start
only fails its own sources. Denied tools (`litsynth.sources.safety`) are never called.
"""

import asyncio
import logging
import os
import random
from collections.abc import Callable, Collection, Mapping
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from pathlib import Path
from types import TracebackType
from typing import Self

from dotenv import dotenv_values
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import Connection
from mcp import ClientSession, StdioServerParameters

from litsynth.core.errors import SourceError
from litsynth.core.models import Paper
from litsynth.sources.base import (
    SEARCH,
    DoiLookup,
    FulltextRoute,
    PoolKind,
    Source,
    SourceQuery,
)
from litsynth.sources.calls import ToolSession, call_tool
from litsynth.sources.config import (
    LookupConfig,
    RouteConfig,
    ServerConfig,
    SourceConfig,
    SourcesConfig,
    expand,
)
from litsynth.sources.fulltext import McpRoute, UnavailableRoute
from litsynth.sources.http import RateLimiter, Sleep
from litsynth.sources.lookup import McpLookup, UnavailableLookup
from litsynth.sources.parsing import ToolResultError, extract_records, parse_records
from litsynth.sources.server_log import ServerLog, WatchedSession
from litsynth.sources.templates import render

logger = logging.getLogger(__name__)

#: Variables passed to every server when set: proxies, and uv settings so ``uvx`` finds packages.
PASSTHROUGH = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy")
PASSTHROUGH_PREFIXES = ("UV_",)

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
    env.update(server.fixed_env)
    for target, ours in server.env.items():
        if environ.get(ours):
            env[target] = environ[ours]
    return env


class McpSource:
    """A source backed by one tool of an MCP server session."""

    def __init__(
        self,
        name: str,
        config: SourceConfig,
        session: ToolSession,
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
        if self.config.max_limit is not None and query.limit > self.config.max_limit:
            query = query.model_copy(update={"limit": self.config.max_limit})
        dated = self.config.dated_arguments if query.since else {}
        arguments = render({**self.config.arguments, **dated}, query)
        result = await call_tool(
            self.session,
            self.name,
            self.config.tool,
            arguments,
            self.config,
            limiter=self.limiter,
            sleep=self._sleep,
            jitter=self._jitter,
        )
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
    """Starts the servers that the enabled sources or full-text routes need, and builds them.

    Use as ``async with McpSourcePool(config) as pool: ... pool.sources ...``; the servers stop
    on exit. ``kinds`` says what to open: scholarly ``sources``, full-text ``routes``, ``web``
    sources (also in ``sources``), ``abstracts`` for the ``lookups``, or several.
    ``open_session`` replaces the stdio launcher in tests.
    """

    def __init__(
        self,
        config: SourcesConfig,
        *,
        kinds: Collection[PoolKind] = SEARCH,
        save_path: Path = Path("data") / "fulltext",
        environ: Mapping[str, str] | None = None,
        open_session: SessionOpener | None = None,
    ) -> None:
        self.config = config
        self.kinds = frozenset(kinds)
        self.save_path = save_path.resolve()
        self.environ = load_environment() if environ is None else dict(environ)
        self._open_session = open_session or self._default_opener()
        #: Logs of the servers that report some failures only there; not with a test opener.
        self._logs = {} if open_session else {s: ServerLog(s) for s in config.logged_servers}
        self._stack = AsyncExitStack()
        self.sources: dict[str, Source] = {}
        #: Sources left out because their server needs variables that are not set.
        self.skipped: dict[str, str] = {}
        self.routes: dict[str, FulltextRoute] = {}
        #: Routes left out because their server needs variables that are not set.
        self.skipped_routes: dict[str, str] = {}
        self.lookups: dict[str, DoiLookup] = {}
        #: Lookups left out because their server needs variables that are not set.
        self.skipped_lookups: dict[str, str] = {}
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
        return self._source(name).total_timeout_seconds

    def max_queries(self, name: str) -> int | None:
        """Most queries source ``name`` runs per search, or None for all."""
        return self._source(name).max_queries

    def hides_errors(self, name: str) -> bool:
        """Whether an empty answer from source ``name`` may be a failure it does not report."""
        return self._source(name).hides_errors

    def _source(self, name: str) -> SourceConfig:
        return self.config.sources.get(name) or self.config.web[name]

    def route_timeout(self, name: str) -> float:
        """Longest one fetch through route ``name`` may take, retries included."""
        return self.config.fulltext[name].total_timeout_seconds

    def lookup_timeout(self, name: str) -> float:
        """Longest lookup ``name`` may take, all batches and retries included."""
        return self.config.abstracts[name].total_timeout_seconds

    def _with_env[T: SourceConfig | RouteConfig | LookupConfig](
        self, entries: Mapping[str, T], skipped: dict[str, str]
    ) -> dict[str, T]:
        """``entries`` whose server has the variables it needs; the others go to ``skipped``."""
        usable: dict[str, T] = {}
        for name, entry in entries.items():
            missing = self.config.servers[entry.server].missing_env(self.environ)
            if missing:
                skipped[name] = f"needs {', '.join(missing)} in .env"
                logger.info("%r skipped: %s", name, skipped[name])
            else:
                usable[name] = entry
        return usable

    def _open(self, server: str) -> AbstractAsyncContextManager[ClientSession]:
        """A session on ``server``, with its stderr captured if a source needs it."""
        if server not in self._logs:
            return self._open_session(server)
        config = self.config.servers[server]
        parameters = StdioServerParameters(
            command=config.command or "",  # ServerConfig requires it for stdio
            args=list(config.args),
            env=server_env(config, self.environ),
        )
        return self._logs[server].session(parameters)

    def _session_for(
        self, entry: SourceConfig | LookupConfig, results_path: str | None = None
    ) -> ToolSession:
        """The session ``entry`` calls, checking empty answers against the log if it can."""
        session = self._sessions[entry.server]
        log = self._logs.get(entry.server)
        if log is None or entry.error_log is None:
            return session
        return WatchedSession(session, log, entry.error_log, results_path)

    async def _start(self, servers: set[str]) -> dict[str, str]:
        """Open a session per server; return why each server that failed could not start."""
        failures: dict[str, str] = {}
        self._tools: dict[str, set[str]] = {}
        for server in sorted(servers):
            try:
                session = await self._stack.enter_async_context(self._open(server))
                listed = await session.list_tools()
            except Exception as error:  # a server can fail in many ways; keep the others
                logger.warning("MCP server %r could not start: %s", server, error)
                failures[server] = f"MCP server {server!r} could not start ({type(error).__name__})"
                continue
            self._tools[server] = {tool.name for tool in listed.tools}
            self._sessions[server] = session
        return failures

    def _problem(
        self, entry: SourceConfig | RouteConfig | LookupConfig, failures: Mapping[str, str]
    ) -> str | None:
        if entry.server in failures:
            return failures[entry.server]
        if entry.tool not in self._tools[entry.server]:
            return f"server {entry.server!r} has no tool {entry.tool!r}"
        return None

    async def __aenter__(self) -> Self:
        searchable = {
            **(self.config.enabled if "search" in self.kinds else {}),
            **(self.config.enabled_web if "web" in self.kinds else {}),
        }
        sources = self._with_env(searchable, self.skipped)
        routes = self._with_env(
            self.config.enabled_routes if "fulltext" in self.kinds else {}, self.skipped_routes
        )
        lookups = self._with_env(
            self.config.enabled_lookups if "abstracts" in self.kinds else {}, self.skipped_lookups
        )
        servers = {e.server for e in sources.values()} | {e.server for e in routes.values()}
        servers |= {e.server for e in lookups.values()}
        failures = await self._start(servers)
        for name, source in sources.items():
            problem = self._problem(source, failures)
            self.sources[name] = (
                UnavailableSource(name, problem)
                if problem
                else McpSource(name, source, self._session_for(source, source.results_path))
            )
        if routes:
            self.save_path.mkdir(parents=True, exist_ok=True)
        for name, route in routes.items():
            problem = self._problem(route, failures)
            self.routes[name] = (
                UnavailableRoute(name, route, problem)
                if problem
                else McpRoute(name, route, self._sessions[route.server], self.save_path)
            )
        for name, lookup in lookups.items():
            problem = self._problem(lookup, failures)
            self.lookups[name] = (
                UnavailableLookup(name, lookup, problem)
                if problem
                else McpLookup(name, lookup, self._session_for(lookup))
            )
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            await self._stack.aclose()
        except Exception as error:  # e.g. a late answer to a call we stopped waiting for
            logger.warning("MCP servers did not stop cleanly: %r", error)
