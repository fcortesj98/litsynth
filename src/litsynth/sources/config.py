"""``config/sources.yaml``: the MCP servers to start and the search tools used as sources.

Each source is one search tool of one server, so adding a source is a YAML entry, not code.
The file holds no environment-specific value: ``env`` maps a server's variable to the *name* of
one of our variables (``.env`` or the environment), never to a value. See
``docs/adr/0010-mcp-first-sources.md``.
"""

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Self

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
    total_timeout_seconds: float = Field(
        default=90.0,
        gt=0,
        le=600,
        description="Longest one search may take, retries included; the source is then dropped.",
    )


_VARIABLE = re.compile(r"\$\{([^}]*)\}")


def variables(text: str) -> list[str]:
    """Names of the ``${VAR}`` references in ``text``."""
    return _VARIABLE.findall(text)


def expand(text: str, environ: Mapping[str, str]) -> str:
    """``text`` with each ``${VAR}`` replaced by its value; a missing variable gives ``""``."""
    return _VARIABLE.sub(lambda m: environ.get(m.group(1), ""), text)


class ServerConfig(_Model):
    """An MCP server: a subprocess (``stdio``) or a remote endpoint (``streamable_http``)."""

    transport: Literal["stdio", "streamable_http"] = "stdio"
    command: str | None = Field(default=None, min_length=1)
    args: tuple[str, ...] = ()
    env: dict[str, str] = Field(
        default_factory=dict,
        description="Server variable -> name of our variable whose value it receives (stdio).",
    )
    url: str | None = Field(default=None, pattern=r"^https://", description="Endpoint (HTTP).")
    headers: dict[str, str] = Field(
        default_factory=dict, description="HTTP headers; values may use ${VAR} from .env."
    )
    enabled_if_env: tuple[str, ...] = Field(
        default=(), description="Skip this server quietly unless all these variables are set."
    )
    enabled: bool = True

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.transport == "stdio" and (self.command is None or self.url or self.headers):
            raise ValueError("a stdio server needs `command` and takes no `url` or `headers`")
        if self.transport == "streamable_http" and (
            self.url is None or self.command or self.args or self.env
        ):
            raise ValueError("an HTTP server needs `url` and takes no `command`, `args` or `env`")
        names = [*self.env, *self.env.values(), *self.enabled_if_env]
        names += [name for value in self.headers.values() for name in variables(value)]
        for name in names:
            if not name.isidentifier():
                raise ValueError(f"expected a variable name, got {name!r}")
        return self

    def missing_env(self, environ: Mapping[str, str]) -> list[str]:
        """Variables in `enabled_if_env` that are not set."""
        return [name for name in self.enabled_if_env if not environ.get(name)]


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
    results_path: str | None = Field(
        default=None, description="Dotted path to the record list, if not found automatically."
    )
    max_limit: int | None = Field(
        default=None, ge=1, description="Most results the tool accepts per call."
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
