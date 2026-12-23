from pathlib import Path

import pytest

from litsynth.core.errors import RetrievalError
from litsynth.retrieval.config import RetrievalConfig

REPO_CONFIG = Path(__file__).parents[3] / "config"


def test_the_shipped_config_names_an_exact_model() -> None:
    config = RetrievalConfig.load(REPO_CONFIG / "retrieval.yaml")
    assert config.embedding.revision is not None
    assert config.passages.max_tokens < 512  # what the model reads


@pytest.mark.parametrize(
    "text",
    [
        "unknown: 1",
        "passages: {max_tokens: 50, overlap_tokens: 50}",
        "search: {weights: {meaning: -1, keywords: 1}}",
        "search: {weights: {metadata: 1}}",
        "search: {weights: {}}",
        "search: {weights: {colour: 1}}",
        "[",
    ],
)
def test_invalid_configs(tmp_path: Path, text: str) -> None:
    path = tmp_path / "retrieval.yaml"
    path.write_text(text)
    with pytest.raises(RetrievalError, match="invalid retrieval config"):
        RetrievalConfig.load(path)


def test_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(RetrievalError, match="invalid retrieval config"):
        RetrievalConfig.load(tmp_path / "retrieval.yaml")
