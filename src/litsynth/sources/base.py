"""The interface every scholarly source implements, whatever it is backed by.

A source is either a direct HTTP client (``litsynth.sources.clients``) or a third-party MCP
server declared in ``config/sources.yaml``. Both return `Paper` records. See
``docs/adr/0009-source-layer.md``.
"""

from datetime import date
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from litsynth.core.models import Paper


class SourceQuery(BaseModel):
    """One search request, as every source receives it."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    text: str = Field(min_length=1, description="Free-text query.")
    since: date | None = Field(
        default=None, description="Only works published on or after this date, if supported."
    )
    limit: int = Field(default=25, ge=1, le=200, description="Most results to return.")


@runtime_checkable
class Source(Protocol):
    """A searchable source. Raises `SourceError` when it cannot answer."""

    name: str

    async def search(self, query: SourceQuery) -> list[Paper]: ...
