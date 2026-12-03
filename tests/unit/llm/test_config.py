from pathlib import Path

import pytest

from litsynth.core.errors import LLMConfigError
from litsynth.llm.config import ModelOverride, ModelsConfig, ModelSpec

REPO_CONFIG = Path(__file__).parents[3] / "config" / "models.yaml"


def test_repository_models_config_is_valid() -> None:
    config = ModelsConfig.load(REPO_CONFIG)
    assert config.default == ModelSpec(backend="openai_compatible")
    assert config.default.temperature is None
    assert config.agents == {}


def test_agent_without_override_uses_default() -> None:
    config = ModelsConfig(default=ModelSpec(temperature=0.3))
    assert config.spec_for("anything") == ModelSpec(temperature=0.3)


def test_override_changes_only_set_fields() -> None:
    config = ModelsConfig(
        default=ModelSpec(temperature=0.2, timeout=30),
        agents={"screening": ModelOverride(max_tokens=500)},
    )
    assert config.spec_for("screening") == ModelSpec(temperature=0.2, timeout=30, max_tokens=500)


def test_switching_backend_does_not_inherit_model_name() -> None:
    config = ModelsConfig(
        default=ModelSpec(model="hosted-model"),
        agents={
            "local": ModelOverride(backend="ollama"),
            "local_named": ModelOverride(backend="ollama", model="qwen3:8b"),
            "same_backend": ModelOverride(temperature=1),
        },
    )
    assert config.spec_for("local").model is None
    assert config.spec_for("local_named").model == "qwen3:8b"
    assert config.spec_for("same_backend").model == "hosted-model"


def test_load_yaml_with_overrides(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(
        "default:\n  backend: openai_compatible\n"
        "agents:\n  screening:\n    backend: ollama\n    model: qwen3:8b\n"
    )
    spec = ModelsConfig.load(path).spec_for("screening")
    assert spec.backend == "ollama"
    assert spec.model == "qwen3:8b"


def test_empty_file_gives_defaults(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text("")
    assert ModelsConfig.load(path) == ModelsConfig()


@pytest.mark.parametrize(
    "content",
    [
        "default:\n  backend: anthropic_direct\n",
        "default:\n  temperature: 5\n",
        "agents:\n  x:\n    api_key: nope\n",
        "default: [\n",
    ],
)
def test_invalid_models_config(tmp_path: Path, content: str) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(content)
    with pytest.raises(LLMConfigError, match="invalid models config"):
        ModelsConfig.load(path)


def test_missing_models_config(tmp_path: Path) -> None:
    with pytest.raises(LLMConfigError, match="invalid models config"):
        ModelsConfig.load(tmp_path / "missing.yaml")
