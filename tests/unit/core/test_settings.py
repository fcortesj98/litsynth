from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from litsynth.core.settings import Settings, load_settings

ENV_VARS = (
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL",
    "LLM_PRICE_INPUT_PER_MTOK",
    "LLM_PRICE_OUTPUT_PER_MTOK",
    "OLLAMA_BASE_URL",
    "LITSYNTH_CONTACT_EMAIL",
    "LITSYNTH_DATA_DIR",
    "LITSYNTH_RUN_COST_CAP_USD",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Isolate tests from the developer's environment and any local .env file."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def test_defaults() -> None:
    settings = load_settings()
    assert settings.llm_base_url is None
    assert settings.llm_api_key is None
    assert settings.llm_model is None
    assert str(settings.ollama_base_url) == "http://localhost:11434/"
    assert settings.contact_email is None
    assert settings.registry_path == Path("data") / "registry.sqlite3"
    assert settings.run_cost_cap_usd == Decimal("1.00")


def test_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example.org/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    monkeypatch.setenv("LITSYNTH_CONTACT_EMAIL", "dev@example.org")
    monkeypatch.setenv("LITSYNTH_DATA_DIR", "state")
    settings = load_settings()
    assert str(settings.llm_base_url) == "https://llm.example.org/v1"
    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "sk-test"
    assert settings.llm_model == "some-model"
    assert settings.contact_email == "dev@example.org"
    assert settings.registry_path == Path("state") / "registry.sqlite3"


def test_reads_dotenv_file_and_ignores_empty_values(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("LLM_BASE_URL=\nLLM_API_KEY=\nLLM_MODEL=from-dotenv\n")
    settings = load_settings()
    assert settings.llm_base_url is None
    assert settings.llm_api_key is None
    assert settings.llm_model == "from-dotenv"


def test_environment_overrides_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("LLM_MODEL=from-dotenv\n")
    monkeypatch.setenv("LLM_MODEL", "from-env")
    assert load_settings().llm_model == "from-env"


def test_keyword_overrides_win(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "from-env")
    monkeypatch.setenv("LITSYNTH_DATA_DIR", "from-env")
    settings = load_settings(llm_model="from-kwargs", data_dir="from-kwargs")
    assert settings.llm_model == "from-kwargs"
    assert settings.data_dir == Path("from-kwargs")


def test_api_key_is_never_shown() -> None:
    settings = Settings(llm_api_key="sk-secret-value")
    assert "sk-secret-value" not in repr(settings)
    assert "sk-secret-value" not in str(settings)
    assert "sk-secret-value" not in settings.model_dump_json()


def test_reads_prices_as_decimals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PRICE_INPUT_PER_MTOK", "0.15")
    monkeypatch.setenv("LLM_PRICE_OUTPUT_PER_MTOK", "0.6")
    settings = load_settings()
    assert settings.llm_price_input_per_mtok == Decimal("0.15")
    assert settings.llm_price_output_per_mtok == Decimal("0.6")


def test_reads_run_cost_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITSYNTH_RUN_COST_CAP_USD", "0.25")
    assert load_settings().run_cost_cap_usd == Decimal("0.25")


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("LITSYNTH_CONTACT_EMAIL", "not-an-email"),
        ("LLM_BASE_URL", "not a url"),
        ("LLM_PRICE_INPUT_PER_MTOK", "-1"),
        ("LLM_PRICE_OUTPUT_PER_MTOK", "cheap"),
        ("LITSYNTH_RUN_COST_CAP_USD", "-0.01"),
    ],
)
def test_invalid_values_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        load_settings()


def test_settings_are_immutable() -> None:
    settings = load_settings()
    with pytest.raises(ValidationError):
        settings.llm_model = "other"  # type: ignore[misc]
