"""Runtime settings, read from environment variables and ``.env``.

Variable names match ``.env.example``. Empty values count as unset, so a copied
``.env.example`` with blank keys is valid. There is no global settings object: build one with
`load_settings` at the entry point and pass it to what needs it.
"""

import re
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import Field, HttpUrl, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
        validate_by_name=True,
    )

    # Environment names are matched case-insensitively: llm_base_url <- LLM_BASE_URL.
    llm_base_url: HttpUrl | None = None
    llm_api_key: SecretStr | None = None
    llm_model: str | None = None
    # USD per 1M tokens for the OpenAI-compatible endpoint. Required to use it, so the per-run
    # cost cap can always be enforced (ADR 0005).
    llm_price_input_per_mtok: Decimal | None = Field(default=None, ge=0)
    llm_price_output_per_mtok: Decimal | None = Field(default=None, ge=0)
    ollama_base_url: HttpUrl = HttpUrl("http://localhost:11434")
    contact_email: str | None = Field(
        default=None,
        validation_alias="LITSYNTH_CONTACT_EMAIL",
        description="Sent in API user agents where providers ask for one (OpenAlex, Unpaywall).",
    )
    run_cost_cap_usd: Decimal = Field(
        default=Decimal("1.00"),
        ge=0,
        validation_alias="LITSYNTH_RUN_COST_CAP_USD",
        description="Per-run cap on hosted LLM spend in USD; 0 disables hosted calls (ADR 0006).",
    )
    data_dir: Path = Field(
        default=Path("data"),
        validation_alias="LITSYNTH_DATA_DIR",
        description="Directory for local state such as the paper registry.",
    )

    @field_validator("contact_email")
    @classmethod
    def _check_email(cls, value: str | None) -> str | None:
        if value is not None and not _EMAIL_RE.fullmatch(value):
            raise ValueError("LITSYNTH_CONTACT_EMAIL must be an email address")
        return value

    @property
    def registry_path(self) -> Path:
        """SQLite file holding the paper registry."""
        return self.data_dir / "registry.sqlite3"

    @property
    def passages_path(self) -> Path:
        """Folder holding the passage index, which is built from the registry."""
        return self.data_dir / "passages"


def load_settings(**overrides: Any) -> Settings:
    """Build settings from the environment and ``.env``; keyword overrides win."""
    return Settings(**overrides)
