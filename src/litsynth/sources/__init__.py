"""The source layer: searching scholarly sources for `Paper` records through MCP servers.

See ``docs/adr/0009-source-layer.md``.
"""

from litsynth.sources.base import Source, SourceQuery
from litsynth.sources.config import ServerConfig, SourceConfig, SourcesConfig, SourceSettings
from litsynth.sources.http import RateLimiter, SourceHttp, build_http_client, user_agent

__all__ = [
    "RateLimiter",
    "ServerConfig",
    "Source",
    "SourceConfig",
    "SourceHttp",
    "SourceQuery",
    "SourceSettings",
    "SourcesConfig",
    "build_http_client",
    "user_agent",
]
