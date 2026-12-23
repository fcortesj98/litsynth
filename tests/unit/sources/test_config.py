from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from litsynth.core.errors import SourceConfigError
from litsynth.sources import SourceQuery, SourcesConfig
from litsynth.sources.config import expand, variables

CONFIG = Path(__file__).parents[3] / "config" / "sources.yaml"
SERVER = {"command": "uvx", "args": ["some-server"]}
SOURCE = {"server": "s", "tool": "search", "arguments": {"query": "{text}"}}


def load(tmp_path: Path, data: dict[str, Any]) -> SourcesConfig:
    path = tmp_path / "sources.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return SourcesConfig.load(path)


def test_shipped_config_enables_the_open_sources() -> None:
    config = SourcesConfig.load(CONFIG)
    assert set(config.enabled) == {
        "openalex",
        "crossref",
        "arxiv",
        "semantic_scholar",
        "hal",
        "pubmed",
        "europe_pmc",
        "google_scholar",
    }
    serpapi = config.servers["serpapi"]
    assert serpapi.missing_env({}) == ["SERPAPI_API_KEY"]
    assert serpapi.missing_env({"SERPAPI_API_KEY": "k"}) == []
    assert "${SERPAPI_API_KEY}" in serpapi.headers["Authorization"]
    assert config.sources["arxiv"].rate_per_second <= 1 / 3
    assert config.servers["paper_search"].env["PAPER_SEARCH_MCP_OPENALEX_EMAIL"] == (
        "LITSYNTH_CONTACT_EMAIL"
    )


def test_enabled_skips_disabled_sources_and_servers(tmp_path: Path) -> None:
    config = load(
        tmp_path,
        {
            "servers": {"s": SERVER, "off": {**SERVER, "enabled": False}},
            "sources": {
                "a": SOURCE,
                "b": {**SOURCE, "enabled": False},
                "c": {**SOURCE, "server": "off"},
            },
        },
    )
    assert list(config.enabled) == ["a"]


def test_empty_file_means_no_sources(tmp_path: Path) -> None:
    path = tmp_path / "sources.yaml"
    path.write_text("", encoding="utf-8")
    assert SourcesConfig.load(path).sources == {}


@pytest.mark.parametrize(
    ("source", "servers", "message"),
    [
        ({**SOURCE, "server": "missing"}, {"s": SERVER}, "unknown server"),
        ({**SOURCE, "tool": "download_scihub"}, {"s": SERVER}, "never called"),
        ({**SOURCE, "tool": "search_google_scholar"}, {"s": SERVER}, "never called"),
        ({**SOURCE, "arguments": {"q": "{query}"}}, {"s": SERVER}, "unknown placeholders"),
        ({**SOURCE, "arguments": {"q": "{text"}}, {"s": SERVER}, "invalid argument template"),
        ({**SOURCE, "fields": {"colour": "c"}}, {"s": SERVER}, "unknown fields"),
        ({**SOURCE, "rate_per_second": 0}, {"s": SERVER}, "rate_per_second"),
        (SOURCE, {"s": {**SERVER, "env": {"A": "not a name"}}}, "variable name"),
        (SOURCE, {"s": {**SERVER, "extra": 1}}, "extra"),
        (SOURCE, {"s": {"args": ["x"]}}, "stdio server needs"),
        (SOURCE, {"s": {**SERVER, "url": "https://x.example"}}, "stdio server needs"),
        (SOURCE, {"s": {"transport": "streamable_http"}}, "HTTP server needs"),
        (SOURCE, {"s": {**SERVER, "transport": "streamable_http", "url": "https://x"}}, "HTTP"),
        (SOURCE, {"s": {"transport": "streamable_http", "url": "http://x"}}, "https"),
        (
            SOURCE,
            {"s": {"transport": "streamable_http", "url": "https://x", "headers": {"A": "${a b}"}}},
            "variable name",
        ),
        (SOURCE, {"s": {**SERVER, "enabled_if_env": ["not-a-name"]}}, "variable name"),
        ({**SOURCE, "max_limit": 0}, {"s": SERVER}, "max_limit"),
        ({**SOURCE, "dated_arguments": {"q": "{when}"}}, {"s": SERVER}, "unknown placeholders"),
        ({**SOURCE, "error_log": "(unclosed"}, {"s": SERVER}, "invalid `error_log` pattern"),
        (
            {**SOURCE, "error_log": "failed"},
            {"s": {"transport": "streamable_http", "url": "https://x"}},
            "needs a stdio server",
        ),
    ],
)
def test_invalid_config_raises(
    tmp_path: Path, source: dict[str, Any], servers: dict[str, Any], message: str
) -> None:
    with pytest.raises(SourceConfigError, match=message):
        load(tmp_path, {"servers": servers, "sources": {"a": source}})


def test_variables_and_expand() -> None:
    assert variables("Bearer ${KEY} ${OTHER}") == ["KEY", "OTHER"]
    assert expand("Bearer ${KEY}/${MISSING}", {"KEY": "k"}) == "Bearer k/"


def test_unreadable_files_raise(tmp_path: Path) -> None:
    with pytest.raises(SourceConfigError):
        SourcesConfig.load(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("sources: [unclosed\n", encoding="utf-8")
    with pytest.raises(SourceConfigError):
        SourcesConfig.load(bad)


def test_source_query_validates() -> None:
    assert SourceQuery(text="  rag  ").text == "rag"
    with pytest.raises(ValidationError):
        SourceQuery(text=" ")
    with pytest.raises(ValidationError):
        SourceQuery(text="rag", limit=0)


def test_shipped_web_sources() -> None:
    config = SourcesConfig.load(CONFIG)
    assert list(config.enabled_web) == ["tavily", "google_web"]
    assert not set(config.enabled_web) & set(config.enabled)
    assert config.servers["litsynth_web"].missing_env({}) == ["TAVILY_API_KEY"]
    assert config.web["google_web"].max_queries == 1


def test_web_sources_are_checked(tmp_path: Path) -> None:
    servers = {"s": SERVER, "off": {**SERVER, "enabled": False}}
    config = load(
        tmp_path, {"servers": servers, "web": {"w": SOURCE, "x": {**SOURCE, "server": "off"}}}
    )
    assert list(config.enabled_web) == ["w"]
    assert config.enabled == {}
    with pytest.raises(SourceConfigError, match="unknown server"):
        load(tmp_path, {"servers": servers, "web": {"w": {**SOURCE, "server": "missing"}}})
    with pytest.raises(SourceConfigError, match="both `sources` and `web`"):
        load(tmp_path, {"servers": servers, "sources": {"w": SOURCE}, "web": {"w": SOURCE}})
