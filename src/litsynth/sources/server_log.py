"""Finding search errors that a server only writes to its log.

Some servers answer a failed search (e.g. HTTP 429) with an empty, successful result and mention
the error only on stderr. `ServerLog` starts such a server with stderr going to a temporary file.
`WatchedSession` reads what was added during a call that returned no records, and turns a line
matching the source's ``error_log`` pattern into a tool error, so the usual retries and notes
apply. See ``docs/adr/0015-hidden-source-errors.md``.
"""

import logging
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, TextContent

from litsynth.sources.calls import ToolSession
from litsynth.sources.parsing import ToolResultError, extract_records

logger = logging.getLogger(__name__)

#: Request URLs hold the query and its parameters: noise in a note, and digits like 429.
_URL = re.compile(r"\s*(?:\b(?:for|with) url:\s*\S+|https?://\S+)", re.IGNORECASE)
#: The source location that the server's log handler adds at the end of a line.
_LOCATION = re.compile(r"\s+\w+\.py:\d+$")
#: Log lines shown when a server fails to start.
_STARTUP_LINES = 20


class ServerLog:
    """The stderr of one stdio server, kept in a temporary file while the server runs."""

    def __init__(self, server: str) -> None:
        self.server = server
        self._path: Path | None = None

    def size(self) -> int:
        """Bytes written so far: a position to pass to `lines`."""
        return self._path.stat().st_size if self._path else 0

    def lines(self, start: int = 0) -> list[str]:
        """The non-empty lines written after position ``start``, with spaces collapsed."""
        if self._path is None:
            return []
        # Read through our own handle: on Windows, one shared with the server shares its position.
        with self._path.open("rb") as file:
            file.seek(start)
            text = file.read().decode("utf-8", errors="replace")
        return [" ".join(line.split()) for line in text.splitlines() if line.strip()]

    @asynccontextmanager
    async def session(self, parameters: StdioServerParameters) -> AsyncIterator[ClientSession]:
        """Start the server and open an initialized session, capturing its stderr."""
        with TemporaryDirectory(prefix="litsynth-", ignore_cleanup_errors=True) as folder:
            self._path = Path(folder) / "stderr.log"
            started = False
            try:
                with self._path.open("w", encoding="utf-8") as errlog:
                    async with (
                        stdio_client(parameters, errlog=errlog) as (read, write),
                        ClientSession(read, write) as session,
                    ):
                        await session.initialize()
                        started = True
                        yield session
            finally:
                level = logging.DEBUG if started else logging.WARNING
                for line in self.lines()[0 if started else -_STARTUP_LINES :]:
                    logger.log(level, "%s: %s", self.server, line)
                self._path = None


def find_error(lines: list[str], pattern: re.Pattern[str]) -> str | None:
    """The last of ``lines`` that matches ``pattern``, from the match on and without URLs."""
    for line in reversed(lines):
        match = pattern.search(line)
        if match:
            return _URL.sub("", _LOCATION.sub("", line[match.start() :])).strip()
    return None


class WatchedSession:
    """A session whose empty answers are checked against the server's log.

    Log lines do not say which call they belong to. If two calls for the same source overlap and
    one fails, an empty answer to the other counts as failed too: better than hiding a failure.
    """

    def __init__(
        self,
        session: ToolSession,
        log: ServerLog,
        pattern: str,
        results_path: str | None = None,
    ) -> None:
        self._session = session
        self._log = log
        self._pattern = re.compile(pattern)
        self._results_path = results_path

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        read_timeout_seconds: timedelta | None = None,
    ) -> CallToolResult:
        start = self._log.size()
        result = await self._session.call_tool(
            name, arguments, read_timeout_seconds=read_timeout_seconds
        )
        if result.isError or not self._is_empty(result):
            return result
        problem = find_error(self._log.lines(start), self._pattern)
        if problem is None:
            return result
        return CallToolResult(content=[TextContent(type="text", text=problem)], isError=True)

    def _is_empty(self, result: CallToolResult) -> bool:
        try:
            return not extract_records(result, self._results_path)
        except ToolResultError:  # reported by the source itself
            return False
