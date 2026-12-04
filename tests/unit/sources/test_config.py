from pathlib import Path

import pytest
from pydantic import ValidationError

from litsynth.core.errors import SourceConfigError
from litsynth.sources import SourceQuery, SourcesConfig, SourceSettings

CONFIG = Path(__file__).parents[3] / "config" / "sources.yaml"


def test_shipped_config_enables_the_open_sources() -> None:
    config = SourcesConfig.load(CONFIG)
    assert set(config.enabled) == {"openalex", "crossref", "arxiv", "semantic_scholar", "hal"}
    assert config.sources["arxiv"].rate_per_second <= 1 / 3


def test_enabled_skips_disabled_sources(tmp_path: Path) -> None:
    path = tmp_path / "sources.yaml"
    path.write_text("sources:\n  a: {}\n  b: {enabled: false}\n", encoding="utf-8")
    config = SourcesConfig.load(path)
    assert list(config.enabled) == ["a"]
    assert config.sources["a"] == SourceSettings()


def test_empty_file_means_no_sources(tmp_path: Path) -> None:
    path = tmp_path / "sources.yaml"
    path.write_text("", encoding="utf-8")
    assert SourcesConfig.load(path).sources == {}


@pytest.mark.parametrize(
    "text",
    [
        "sources:\n  a: {rate_per_second: 0}\n",
        "sources:\n  a: {unknown: 1}\n",
        "other: 1\n",
        "sources: [unclosed\n",
    ],
)
def test_invalid_config_raises(tmp_path: Path, text: str) -> None:
    path = tmp_path / "sources.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SourceConfigError, match="invalid sources config"):
        SourcesConfig.load(path)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(SourceConfigError):
        SourcesConfig.load(tmp_path / "missing.yaml")


def test_source_query_validates() -> None:
    assert SourceQuery(text="  rag  ").text == "rag"
    with pytest.raises(ValidationError):
        SourceQuery(text=" ")
    with pytest.raises(ValidationError):
        SourceQuery(text="rag", limit=0)
