"""Full-text routes: one tool of an MCP server that returns a paper's text from its identifiers.

Routes are declared under ``fulltext:`` in ``config/sources.yaml`` and tried in that order by
the retrieve agent. A route answers with the text and its sections, read from the PDF the tool
saved if there is one and else from its answer, or raises `SourceError` saying why it has none
(tool error, timeout, or an answer too short to be full text). See
``docs/adr/0011-fulltext-routes.md`` and ``docs/adr/0019-structured-full-text.md``.
"""

import asyncio
import logging
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.types import CallToolResult, TextContent

from litsynth.core.errors import SourceError
from litsynth.core.models import PaperIds, ParsedText
from litsynth.parsing import PdfParser, PypdfParser, UnreadablePdfError, parse_text
from litsynth.sources.calls import call_tool, error_summary
from litsynth.sources.config import RouteConfig
from litsynth.sources.http import RateLimiter, Sleep
from litsynth.sources.parsing import lookup
from litsynth.sources.templates import ID_PLACEHOLDERS, fill

logger = logging.getLogger(__name__)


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


def saved_pdf(name: str, values: dict[str, str], save_path: Path) -> Path | None:
    """The file ``name`` stands for, if the tool saved it under ``save_path``.

    Servers write a "/" in an identifier as a folder or as "_".
    """
    folder = save_path.resolve()
    flat = {key: value.replace("/", "_") for key, value in values.items()}
    for choice in (values, flat):
        path = (folder / str(fill(name, choice))).resolve()
        if path.is_relative_to(folder) and path.is_file():
            return path
    return None


class McpRoute:
    """A full-text route backed by one tool of an MCP server session."""

    def __init__(
        self,
        name: str,
        config: RouteConfig,
        session: ClientSession,
        save_path: Path,
        *,
        parser: PdfParser | None = None,
        limiter: RateLimiter | None = None,
        sleep: Sleep = asyncio.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self.name = name
        self.config = config
        self.session = session
        self.save_path = save_path
        self.parser = parser or PypdfParser()
        self.limiter = limiter or RateLimiter(config.rate_per_second, sleep=sleep)
        self._sleep = sleep
        self._jitter = jitter

    def accepts(self, ids: PaperIds) -> bool:
        return self.config.accepts(ids)

    async def fetch(self, ids: PaperIds) -> ParsedText:
        """The paper's full text; raises `SourceError` if this route has none."""
        values = route_values(ids, self.save_path)
        result = await call_tool(
            self.session,
            self.name,
            self.config.tool,
            fill(self.config.arguments, values),
            self.config,
            limiter=self.limiter,
            sleep=self._sleep,
            jitter=self._jitter,
        )
        text = (result_text(result, self.config.text_path) or "").strip()
        parsed = await asyncio.to_thread(self._from_pdf, values)
        if parsed is None:
            parsed = await asyncio.to_thread(parse_text, text)
        length = sum(s.end - s.start for s in parsed.content) if parsed else 0
        if parsed is None or length < self.config.min_chars:
            raw = " ".join(c.text for c in result.content if isinstance(c, TextContent))
            why = error_summary(" ".join(raw.split()))[:200] if not text else text[:200]
            raise SourceError(self.name, f"no full text ({length} characters): {why}")
        return parsed

    def _from_pdf(self, values: dict[str, str]) -> ParsedText | None:
        """The PDF the tool saved, or ``None`` if there is none that can be read."""
        if self.config.pdf_file is None:
            return None
        path = saved_pdf(self.config.pdf_file, values, self.save_path)
        if path is None:
            return None
        try:
            return self.parser.parse(path.read_bytes())
        except (OSError, UnreadablePdfError) as error:
            logger.warning("route %r: could not read the saved PDF: %s", self.name, error)
            return None


class UnavailableRoute:
    """A configured route that cannot be used; every fetch raises `SourceError`."""

    def __init__(self, name: str, config: RouteConfig, reason: str) -> None:
        self.name = name
        self.config = config
        self.reason = reason

    def accepts(self, ids: PaperIds) -> bool:
        return self.config.accepts(ids)

    async def fetch(self, ids: PaperIds) -> ParsedText:
        raise SourceError(self.name, self.reason)
