"""Calling one MCP tool politely: rate limit, timeout, retries of transient errors.

Shared by search sources (`litsynth.sources.mcp`) and full-text routes
(`litsynth.sources.fulltext`). Every failure is reported as a `SourceError`.
"""

import json
import re
from collections.abc import Callable
from datetime import timedelta
from typing import Any, Protocol

import httpx
from mcp.shared.exceptions import McpError
from mcp.types import CallToolResult, TextContent

from litsynth.core.errors import SourceError
from litsynth.sources.config import SourceSettings
from litsynth.sources.http import MAX_BACKOFF_SECONDS, RateLimiter, Sleep
from litsynth.sources.safety import is_denied

#: Tool errors worth retrying: upstream rate limits and timeouts, as servers report them.
TRANSIENT_ERROR = re.compile(
    r"\b(?:429|502|503|504)\b|rate.?limit|too many requests|service unavailable|timed? ?out",
    re.IGNORECASE,
)
#: Keys whose string values explain an error in a JSON error body.
_ERROR_KEYS = re.compile(r"error|message|detail|warning|reason", re.IGNORECASE)


class ToolSession(Protocol):
    """The part of an MCP ``ClientSession`` that calls need."""

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        read_timeout_seconds: timedelta | None = None,
    ) -> CallToolResult: ...


def error_text(content: list[object]) -> str:
    """The text blocks of a tool result, on one line."""
    text = " ".join(c.text for c in content if isinstance(c, TextContent))
    return " ".join(text.split()) or "the tool reported an error"


def error_summary(text: str) -> str:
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


async def call_tool(
    session: ToolSession,
    name: str,
    tool: str,
    arguments: dict[str, Any],
    settings: SourceSettings,
    *,
    limiter: RateLimiter,
    sleep: Sleep,
    jitter: Callable[[], float],
) -> CallToolResult:
    """Call ``tool`` for source or route ``name``; retry timeouts and transient tool errors."""
    if is_denied(tool):  # pragma: no cover - the config already refuses it
        raise SourceError(name, f"tool {tool!r} is denied")
    timeout = timedelta(seconds=settings.timeout_seconds)
    attempts = settings.max_retries + 1
    for attempt in range(attempts):
        await limiter.wait()
        try:
            result = await session.call_tool(tool, arguments, read_timeout_seconds=timeout)
        except McpError as error:
            if error.error.code != httpx.codes.REQUEST_TIMEOUT:
                raise SourceError(name, f"MCP error: {error.error.message}") from error
            problem = "timed out"
        else:
            if not result.isError:
                return result
            text = error_text(list(result.content))
            problem = error_summary(text)[:300]
            if not TRANSIENT_ERROR.search(text):
                raise SourceError(name, problem)
        if attempt + 1 == attempts:
            raise SourceError(name, f"{problem}, after {attempts} attempt(s)")
        await sleep(min(2.0**attempt * (0.5 + jitter()), MAX_BACKOFF_SECONDS))
    raise AssertionError("unreachable")  # pragma: no cover
