"""A stdio MCP server for one publisher's TDM API: ``litsynth-tdm wiley|elsevier|springer``.

One process per publisher, each started only when its key is set (``enabled_if_env`` in
``config/sources.yaml``), so a missing key is reported once and each process sees only its own
key. The single tool, ``fetch_fulltext(doi)``, returns the article's text, with section titles
as Markdown headings and page lines (``--- Page 3 ---``) if it comes from a PDF, or fails
with a short reason (no entitlement, not open access, unreadable response, HTTP error).
"""

import argparse
import os
from collections.abc import Mapping, Sequence

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from litsynth.core.errors import SourceError
from litsynth.core.settings import Settings
from litsynth.mcp_servers.publisher_tdm.publishers import PUBLISHERS, Publisher
from litsynth.mcp_servers.publisher_tdm.text import UnreadableTextError
from litsynth.sources.config import SourceSettings
from litsynth.sources.http import SourceHttp, build_http_client

TOOL = "fetch_fulltext"


def build_server(publisher: Publisher, http: SourceHttp, keys: Mapping[str, str]) -> FastMCP:
    """The server for ``publisher``; ``keys`` holds its variables that are set."""
    server: FastMCP = FastMCP(f"litsynth-tdm-{publisher.name}")
    secrets = [value for value in keys.values() if value]

    def redact(message: str) -> str:
        for secret in secrets:
            message = message.replace(secret, "***")
        return message

    @server.tool(name=TOOL)
    async def fetch_fulltext(doi: str) -> str:
        """Text of the article with this DOI, with its sections, through the publisher's TDM API."""
        if not keys.get(publisher.keys[0]):
            raise ToolError(f"{publisher.keys[0]} is not set")
        try:
            return await publisher.fetch(http, doi.strip(), keys)
        except SourceError as error:
            raise ToolError(redact(error.detail)) from None
        except UnreadableTextError as error:
            raise ToolError(redact(str(error))) from None

    return server


def main(argv: Sequence[str] | None = None, environ: Mapping[str, str] = os.environ) -> None:
    parser = argparse.ArgumentParser(prog="litsynth-tdm", description=__doc__)
    parser.add_argument("publisher", choices=sorted(PUBLISHERS))
    publisher = PUBLISHERS[parser.parse_args(argv).publisher]
    keys = {name: environ[name] for name in publisher.keys if environ.get(name)}
    settings = Settings(_env_file=None, contact_email=environ.get("LITSYNTH_CONTACT_EMAIL"))
    limits = SourceSettings(rate_per_second=publisher.rate_per_second, timeout_seconds=60)
    http = SourceHttp(f"{publisher.name}_tdm", build_http_client(settings), limits)
    build_server(publisher, http, keys).run(show_banner=False)
