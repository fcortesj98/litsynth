"""Full-text routes: one tool of an MCP server that returns a paper's text from its identifiers.

Routes are declared under ``fulltext:`` in ``config/sources.yaml`` and tried in that order by
the retrieve agent. A route answers with the text, or raises `SourceError` saying why it has
none (tool error, timeout, or an answer too short to be full text). See
``docs/adr/0011-fulltext-routes.md``.
"""

import asyncio
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.types import CallToolResult, TextContent

from litsynth.core.errors import SourceError
from litsynth.core.models import PaperIds
from litsynth.sources.calls import call_tool, error_summary
from litsynth.sources.config import RouteConfig
from litsynth.sources.http import RateLimiter, Sleep
from litsynth.sources.parsing import lookup
from litsynth.sources.templates import ID_PLACEHOLDERS, fill


def route_values(ids: PaperIds, save_path: Path) -> dict[str, str]:
    """Placeholder values for a paper: its identifiers that are set, and the download folder."""
    values = {name: value for name in ID_PLACEHOLDERS if (value := getattr(ids, name))}
    return values | {"save_path": str(save_path)}


def result_text(result: CallToolResult, text_path: str | None) -> str | None:
    """The text in a tool result: at ``text_path`` in its JSON, or the result itself."""
    data: Any = result.structuredContent
    if isinstance(data, dict) and set(data) == {"result"}:
        data = data["result"]
    if data is None:
        data = "\n".join(c.text for c in result.content if isinstance(c, TextContent))
    if text_path is not None:
        data = lookup({"_": data}, f"_.{text_path}")  # decodes a JSON string on the way
    return data if isinstance(data, str) else None


class McpRoute:
    """A full-text route backed by one tool of an MCP server session."""

    def __init__(
        self,
        name: str,
        config: RouteConfig,
        session: ClientSession,
        save_path: Path,
        *,
        limiter: RateLimiter | None = None,
        sleep: Sleep = asyncio.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self.name = name
        self.config = config
        self.session = session
        self.save_path = save_path
        self.limiter = limiter or RateLimiter(config.rate_per_second, sleep=sleep)
        self._sleep = sleep
        self._jitter = jitter

    def accepts(self, ids: PaperIds) -> bool:
        return self.config.accepts(ids)

    async def fetch(self, ids: PaperIds) -> str:
        """The paper's full text; raises `SourceError` if this route has none."""
        arguments = fill(self.config.arguments, route_values(ids, self.save_path))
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
        text = (result_text(result, self.config.text_path) or "").strip()
        if len(text) < self.config.min_chars:
            raw = " ".join(c.text for c in result.content if isinstance(c, TextContent))
            why = error_summary(" ".join(raw.split()))[:200] if not text else text[:200]
            raise SourceError(self.name, f"no full text ({len(text)} characters): {why}")
        return text


class UnavailableRoute:
    """A configured route that cannot be used; every fetch raises `SourceError`."""

    def __init__(self, name: str, config: RouteConfig, reason: str) -> None:
        self.name = name
        self.config = config
        self.reason = reason

    def accepts(self, ids: PaperIds) -> bool:
        return self.config.accepts(ids)

    async def fetch(self, ids: PaperIds) -> str:
        raise SourceError(self.name, self.reason)
