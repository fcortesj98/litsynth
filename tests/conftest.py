"""Shared pytest fixtures.

Test layout:
- tests/unit:        no network, no real LLM (respx, fake chat models, in-memory MCP clients)
- tests/contract:    agent I/O schemas and registry discovery
- tests/integration: @pytest.mark.integration, real APIs/models, skipped without keys
- tests/evals:       @pytest.mark.eval, small golden datasets
- tests/fixtures:    recorded responses used by unit tests
"""

from collections.abc import Callable
from pathlib import Path

import pytest

from litsynth.core.settings import Settings


@pytest.fixture
def require_settings() -> Callable[..., Settings]:
    """Load real settings (environment + .env), skipping the test if any field is unset.

    Usage: ``settings = require_settings("llm_api_key", "llm_model")``.
    """

    def load(*fields: str) -> Settings:
        settings = Settings()
        missing = [name.upper() for name in fields if getattr(settings, name) is None]
        if missing:
            pytest.skip(f"needs {', '.join(missing)} in .env or the environment")
        return settings

    return load


FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_text() -> Callable[..., str]:
    """Read a recorded response from ``tests/fixtures``.

    Usage: ``fixture_text("sources", "openalex", "works.json")``.
    """

    def read(*parts: str) -> str:
        return FIXTURES.joinpath(*parts).read_text(encoding="utf-8")

    return read
