"""``config/sources.yaml``: the MCP servers to start and the search tools used as sources.

Each source is one search tool of one server, so adding a source is a YAML entry, not code.
The file holds no environment-specific value: ``env`` maps a server's variable to the *name* of
one of our variables (``.env`` or the environment), never to a value. See
``docs/adr/0010-mcp-first-sources.md``.
"""

from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from litsynth.core.errors import SourceConfigError
from litsynth.core.models import IdType
from litsynth.sources.parsing import DEFAULT_FIELDS
from litsynth.sources.safety import check_tool
from litsynth.sources.templates import PLACEHOLDERS, placeholders


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceSettings(_Model):
    """Call limits for one source."""

    enabled: bool = True
    rate_per_second: float = Field(
        default=1.0, gt=0, le=50, description="Most calls per second to this source."
    )
    max_retries: int = Field(default=3, ge=0, le=10)
    timeout_seconds: float = Field(default=30.0, gt=0, le=300)


class ServerConfig(_Model):
    """An MCP server started as a subprocess (stdio transport)."""

    command: str = Field(min_length=1)
    args: tuple[str, ...] = ()
    env: dict[str, str] = Field(
        default_factory=dict,
        description="Server variable -> name of our variable whose value it receives.",
    )
    enabled: bool = True

    @model_validator(mode="after")
    def _check_env_names(self) -> Self:
        for name in (*self.env, *self.env.values()):
            if not name.isidentifier():
                raise ValueError(f"env entries must be variable names, got {name!r}")
        return self


class SourceConfig(SourceSettings):
    """One search tool of one server, used as a source."""

    server: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(
        description="Tool arguments; strings may use {text}, {limit}, {since}, {since_year}."
    )
    id_type: IdType | None = Field(
        default=None, description="What kind of identifier the record's ID field holds."
    )
    fields: dict[str, str] = Field(
        default_factory=dict,
        description="Paper field -> record path, overriding parsing.DEFAULT_FIELDS.",
    )

    @model_validator(mode="after")
    def _check_template(self) -> Self:
        check_tool(self.tool)
        try:
            unknown = set(placeholders(self.arguments)) - PLACEHOLDERS
        except ValueError as error:
            raise ValueError(f"invalid argument template: {error}") from error
        bad_fields = sorted(set(self.fields) - set(DEFAULT_FIELDS))
        if bad_fields:
            raise ValueError(f"unknown fields {bad_fields}; use {sorted(DEFAULT_FIELDS)}")
        if unknown:
            raise ValueError(f"unknown placeholders {sorted(unknown)}; use {sorted(PLACEHOLDERS)}")
        return self


class SourcesConfig(_Model):
    servers: dict[str, ServerConfig] = Field(default_factory=dict)
    sources: dict[str, SourceConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_servers(self) -> Self:
        for name, source in self.sources.items():
            if source.server not in self.servers:
                raise ValueError(f"source {name!r} names unknown server {source.server!r}")
        return self

    @property
    def enabled(self) -> dict[str, SourceConfig]:
        """Sources that are enabled, on a server that is enabled."""
        return {
            name: source
            for name, source in self.sources.items()
            if source.enabled and self.servers[source.server].enabled
        }

    @classmethod
    def load(cls, path: Path) -> Self:
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            return cls.model_validate(raw)
        except (OSError, yaml.YAMLError, ValidationError) as error:
            raise SourceConfigError(f"invalid sources config {path}: {error}") from error
