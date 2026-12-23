"""Settings of the passage search, loaded from ``config/retrieval.yaml``."""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from litsynth.core.errors import RetrievalError

Ranking = Literal["meaning", "keywords", "metadata"]
_WEIGHTS: dict[Ranking, float] = {"meaning": 1.0, "keywords": 1.0, "metadata": 0.25}


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EmbeddingConfig(_Config):
    """The local sentence-transformers model that turns texts into vectors."""

    model: str = Field(default="BAAI/bge-small-en-v1.5", description="Hugging Face name or folder.")
    revision: str | None = Field(default=None, description="Exact version of the model.")
    query_prefix: str = Field(
        default="", description="Put before a query, not before passages, if the model wants it."
    )
    batch_size: int = Field(default=32, ge=1)


class PassageConfig(_Config):
    """Sizes in tokens of the embedding model."""

    max_tokens: int = Field(default=350, ge=20)
    overlap_tokens: int = Field(default=50, ge=0)

    @model_validator(mode="after")
    def _overlap_is_smaller(self) -> Self:
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError("overlap_tokens must be less than max_tokens")
        return self


class SearchConfig(_Config):
    candidates: int = Field(default=50, ge=1, description="Passages taken from each ranking.")
    rank_constant: int = Field(default=60, ge=1, description="`k` of reciprocal rank fusion.")
    weights: dict[Ranking, float] = Field(
        default=_WEIGHTS,
        description="Weight of each ranking; one that is left out or 0 is not used.",
    )
    hnsw_above: int = Field(
        default=50_000, ge=1000, description="Passages from which vectors get an HNSW index."
    )

    @model_validator(mode="after")
    def _can_find_something(self) -> Self:
        if min(self.weights.values(), default=0) < 0:
            raise ValueError("weights must not be negative")
        if not (self.weights.get("meaning") or self.weights.get("keywords")):
            raise ValueError("the meaning or the keywords ranking needs a weight above 0")
        return self


class RetrievalConfig(_Config):
    embedding: EmbeddingConfig = EmbeddingConfig()
    passages: PassageConfig = PassageConfig()
    search: SearchConfig = SearchConfig()

    @classmethod
    def load(cls, path: Path) -> Self:
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            return cls.model_validate(raw)
        except (OSError, yaml.YAMLError, ValidationError) as error:
            raise RetrievalError(f"invalid retrieval config {path}: {error}") from error
