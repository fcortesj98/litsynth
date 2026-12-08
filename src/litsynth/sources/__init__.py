"""The source layer: searching scholarly sources for `Paper` records through MCP servers.

See ``docs/adr/0009-source-layer.md`` and ``docs/adr/0010-mcp-first-sources.md``.
"""

from litsynth.sources.base import Source, SourcePool, SourcePoolFactory, SourceQuery
from litsynth.sources.config import ServerConfig, SourceConfig, SourcesConfig, SourceSettings
from litsynth.sources.http import RateLimiter, SourceHttp, build_http_client, user_agent
from litsynth.sources.mcp import McpSource, McpSourcePool, UnavailableSource

__all__ = [
    "McpSource",
    "McpSourcePool",
    "RateLimiter",
    "ServerConfig",
    "Source",
    "SourceConfig",
    "SourceHttp",
    "SourcePool",
    "SourcePoolFactory",
    "SourceQuery",
    "SourceSettings",
    "SourcesConfig",
    "UnavailableSource",
    "build_http_client",
    "user_agent",
]
