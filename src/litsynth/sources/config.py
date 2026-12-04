"""``config/sources.yaml``: which sources are enabled and how fast they may be called.

It holds no environment-specific value: API keys and the contact email live in ``.env``.
"""

from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from litsynth.core.errors import SourceConfigError


class SourceSettings(BaseModel):
    """Settings for one direct source client."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    rate_per_second: float = Field(
        default=1.0, gt=0, le=50, description="Most requests per second to this source."
    )
    max_retries: int = Field(default=3, ge=0, le=10)
    timeout_seconds: float = Field(default=30.0, gt=0, le=300)


class SourcesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sources: dict[str, SourceSettings] = Field(default_factory=dict)

    @property
    def enabled(self) -> dict[str, SourceSettings]:
        return {name: s for name, s in self.sources.items() if s.enabled}

    @classmethod
    def load(cls, path: Path) -> Self:
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            return cls.model_validate(raw)
        except (OSError, yaml.YAMLError, ValidationError) as error:
            raise SourceConfigError(f"invalid sources config {path}: {error}") from error
