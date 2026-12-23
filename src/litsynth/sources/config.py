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
from litsynth.core.models import IdType, PaperIds
from litsynth.sources.parsing import DEFAULT_FIELDS
from litsynth.sources.safety import check_tool
from litsynth.sources.templates import (
    ID_PLACEHOLDERS,
    LOOKUP_PLACEHOLDERS,
    PLACEHOLDERS,
    ROUTE_PLACEHOLDERS,
    placeholders,
)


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
    fixed_env: dict[str, str] = Field(
        default_factory=dict,
        description="Server variable -> constant value, e.g. a size limit (stdio; no secrets).",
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
            self.url is None or self.command or self.args or self.env or self.fixed_env
        ):
            raise ValueError("an HTTP server needs `url` and takes no `command`, `args` or `env`")
        names = [*self.env, *self.env.values(), *self.fixed_env, *self.enabled_if_env]
        names += [name for value in self.headers.values() for name in variables(value)]
        for name in names:
            if not name.isidentifier():
                raise ValueError(f"expected a variable name, got {name!r}")
        return self

    def missing_env(self, environ: Mapping[str, str]) -> list[str]:
        """Variables in `enabled_if_env` that are not set."""
        return [name for name in self.enabled_if_env if not environ.get(name)]


def _check_pattern(pattern: str | None) -> None:
    try:
        re.compile(pattern or "")
    except re.error as error:
        raise ValueError(f"invalid `error_log` pattern: {error}") from error


class SourceConfig(SourceSettings):
    """One search tool of one server, used as a source."""

    server: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(
        description=(
            "Tool arguments; strings may use {text}, {text_terms}, {limit}, {since}, {since_year}."
        )
    )
    dated_arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments that replace those of the same name when the search has a date.",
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
    max_queries: int | None = Field(
        default=None,
        ge=1,
        description="Most queries per search (the first ones); e.g. 1 for paid sources.",
    )
    fields: dict[str, str] = Field(
        default_factory=dict,
        description="Paper field -> record path, overriding parsing.DEFAULT_FIELDS.",
    )
    error_log: str | None = Field(
        default=None,
        min_length=1,
        description="Regex for the server's stderr lines that mean this search failed, for "
        "servers that answer a failed search with an empty list (stdio only).",
    )
    hides_errors: bool = Field(
        default=False,
        description="The server can hide failures without a trace; notes on empty results say so.",
    )

    @model_validator(mode="after")
    def _check_template(self) -> Self:
        check_tool(self.tool)
        try:
            used = {*placeholders(self.arguments), *placeholders(self.dated_arguments)}
            unknown = used - PLACEHOLDERS
        except ValueError as error:
            raise ValueError(f"invalid argument template: {error}") from error
        _check_pattern(self.error_log)
        bad_fields = sorted(set(self.fields) - set(DEFAULT_FIELDS))
        if bad_fields:
            raise ValueError(f"unknown fields {bad_fields}; use {sorted(DEFAULT_FIELDS)}")
        if unknown:
            raise ValueError(f"unknown placeholders {sorted(unknown)}; use {sorted(PLACEHOLDERS)}")
        return self


IdName = Literal["doi", "arxiv", "pmid", "pmcid", "s2", "openalex"]


class RouteConfig(SourceSettings):
    """One tool of one server that returns the full text of a paper, given its identifiers."""

    timeout_seconds: float = Field(default=120.0, gt=0, le=300)
    total_timeout_seconds: float = Field(default=150.0, gt=0, le=600)
    server: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(
        description="Tool arguments; strings may use {doi}, {arxiv}, {pmid}, {pmcid}, {s2}, "
        "{openalex} and {save_path}."
    )
    needs: tuple[IdName, ...] = Field(
        min_length=1, description="Identifiers a paper must have for this route to be tried."
    )
    doi_prefixes: tuple[str, ...] = Field(
        default=(), description="Only DOIs starting with one of these (e.g. 10.1016/), if set."
    )
    text_path: str | None = Field(
        default=None, description="Dotted path to the text in a JSON result, if not the result."
    )
    pdf_file: str | None = Field(
        default=None,
        description="Name of the PDF the tool saves in {save_path}, with the same identifiers. "
        "It is read instead of the answer, which has lost the pages and the outline.",
    )
    min_chars: int = Field(
        default=5000,
        ge=1,
        description="Shorter answers, references not counted, are messages or abstracts.",
    )

    @model_validator(mode="after")
    def _check_template(self) -> Self:
        check_tool(self.tool)
        try:
            used = set(placeholders([self.arguments, self.pdf_file]))
        except ValueError as error:
            raise ValueError(f"invalid argument template: {error}") from error
        unknown = used - ROUTE_PLACEHOLDERS
        if unknown:
            raise ValueError(
                f"unknown placeholders {sorted(unknown)}; use {sorted(ROUTE_PLACEHOLDERS)}"
            )
        missing = sorted((used & ID_PLACEHOLDERS) - set(self.needs))
        if missing:
            raise ValueError(f"arguments use {missing}, so `needs` must list them")
        if self.doi_prefixes and "doi" not in self.needs:
            raise ValueError("`doi_prefixes` needs `doi` in `needs`")
        if any(not prefix.startswith("10.") for prefix in self.doi_prefixes):
            raise ValueError("DOI prefixes start with '10.'")
        return self

    def accepts(self, ids: PaperIds) -> bool:
        """Whether a paper with ``ids`` has what this route needs."""
        if any(getattr(ids, name) is None for name in self.needs):
            return False
        return not self.doi_prefixes or (ids.doi or "").startswith(self.doi_prefixes)


class LookupConfig(SourceSettings):
    """One tool of one server that returns records, with abstracts, for a list of DOIs."""

    server: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(
        description="Tool arguments; {dois} is the DOIs of a batch, joined by `|`."
    )
    batch_size: int = Field(default=50, ge=1, le=500, description="Most DOIs per call.")
    error_log: str | None = Field(
        default=None, min_length=1, description="As for sources (stdio only)."
    )

    @model_validator(mode="after")
    def _check_template(self) -> Self:
        check_tool(self.tool)
        _check_pattern(self.error_log)
        try:
            used = set(placeholders(self.arguments))
        except ValueError as error:
            raise ValueError(f"invalid argument template: {error}") from error
        if used != LOOKUP_PLACEHOLDERS:
            raise ValueError(f"arguments must use {{dois}} and nothing else, got {sorted(used)}")
        return self


class SourcesConfig(_Model):
    servers: dict[str, ServerConfig] = Field(default_factory=dict)
    sources: dict[str, SourceConfig] = Field(default_factory=dict)
    fulltext: dict[str, RouteConfig] = Field(
        default_factory=dict, description="Full-text routes, tried in this order."
    )
    web: dict[str, SourceConfig] = Field(
        default_factory=dict, description="Web search sources, used by web research agents."
    )
    abstracts: dict[str, LookupConfig] = Field(
        default_factory=dict, description="Abstract lookups by DOI, tried in this order."
    )

    @model_validator(mode="after")
    def _check_servers(self) -> Self:
        kinds = (
            ("source", self.sources),
            ("route", self.fulltext),
            ("web source", self.web),
            ("lookup", self.abstracts),
        )
        for kind, entries in kinds:
            for name, entry in entries.items():
                if entry.server not in self.servers:
                    raise ValueError(f"{kind} {name!r} names unknown server {entry.server!r}")
        for entry in self._with_error_log():
            if self.servers[entry.server].transport != "stdio":
                raise ValueError(f"tool {entry.tool!r}: `error_log` needs a stdio server")
        shared = sorted(set(self.sources) & set(self.web))
        if shared:
            raise ValueError(f"names used in both `sources` and `web`: {shared}")
        return self

    @property
    def logged_servers(self) -> set[str]:
        """Servers whose stderr is needed to find errors (`SourceConfig.error_log`)."""
        return {entry.server for entry in self._with_error_log()}

    def _with_error_log(self) -> list[SourceConfig | LookupConfig]:
        entries: list[SourceConfig | LookupConfig] = [
            *self.sources.values(),
            *self.web.values(),
            *self.abstracts.values(),
        ]
        return [entry for entry in entries if entry.error_log]

    @property
    def enabled(self) -> dict[str, SourceConfig]:
        """Sources that are enabled, on a server that is enabled."""
        return self._enabled(self.sources)

    @property
    def enabled_web(self) -> dict[str, SourceConfig]:
        """Web sources that are enabled, on a server that is enabled."""
        return self._enabled(self.web)

    def _enabled[T: SourceConfig | RouteConfig | LookupConfig](
        self, entries: dict[str, T]
    ) -> dict[str, T]:
        return {
            name: entry
            for name, entry in entries.items()
            if entry.enabled and self.servers[entry.server].enabled
        }

    @property
    def enabled_routes(self) -> dict[str, RouteConfig]:
        """Full-text routes that are enabled, on a server that is enabled, in order."""
        return self._enabled(self.fulltext)

    @property
    def enabled_lookups(self) -> dict[str, LookupConfig]:
        """Abstract lookups that are enabled, on a server that is enabled, in order."""
        return self._enabled(self.abstracts)

    @classmethod
    def load(cls, path: Path) -> Self:
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            return cls.model_validate(raw)
        except (OSError, yaml.YAMLError, ValidationError) as error:
            raise SourceConfigError(f"invalid sources config {path}: {error}") from error
