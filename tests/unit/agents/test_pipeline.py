from pathlib import Path

import pytest

from litsynth.agents.abstract_lookup import AbstractLookup
from litsynth.agents.base import BaseAgent
from litsynth.agents.basic_search import BasicSearch
from litsynth.agents.llm_screen import LlmScreen
from litsynth.agents.llm_search import LlmSearch
from litsynth.agents.mcp_retrieve import McpRetrieve
from litsynth.agents.pipeline import PipelineConfig, ScreeningSettings, check_pipeline
from litsynth.agents.registry import AgentRegistry, AgentsConfig
from litsynth.agents.stages import STAGES, SearchInput, SearchOutput
from litsynth.agents.stubs import StubSearch
from litsynth.agents.web_research import WebResearch
from litsynth.core.errors import PipelineConfigError
from litsynth.testing.agents import EchoAgent

REPO_CONFIG = Path(__file__).parents[3] / "config"
STUB_STAGES = {s.name: f"stub_{s.name}" for s in STAGES if not s.optional}


@pytest.fixture
def registry() -> AgentRegistry:
    return AgentRegistry.from_config(REPO_CONFIG / "agents.yaml")


def test_repository_pipeline_config_searches_real_sources(registry: AgentRegistry) -> None:
    config = PipelineConfig.load(REPO_CONFIG / "pipeline.yaml")
    assert config.stages == STUB_STAGES | {
        "search": ("llm_search", "web_research"),
        "enrich": "abstract_lookup",
        "screen": "llm_screen",
        "retrieve": "mcp_retrieve",
    }
    assert config.screening == ScreeningSettings()
    resolved = check_pipeline(config, registry)
    assert list(resolved) == [s.name for s in STAGES]
    assert resolved["search"] == (LlmSearch, WebResearch)
    assert resolved["enrich"] == (AbstractLookup,)
    assert resolved["screen"] == (LlmScreen,)
    assert resolved["retrieve"] == (McpRetrieve,)


def test_screening_settings_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "pipeline.yaml"
    path.write_text(
        "stages:\n"
        + "".join(f"  {stage}: {agent}\n" for stage, agent in STUB_STAGES.items())
        + "screening:\n  max_full_text: 0\n  title_rule: false\n"
        + "  extra_generic_subjects: [maintenance]\n"
    )
    screening = PipelineConfig.load(path).screening
    assert (screening.max_full_text, screening.title_rule) == (0, False)
    assert screening.extra_generic_subjects == ("maintenance",)


def _stages(**overrides: str) -> str:
    stages = STUB_STAGES | overrides
    return "stages:\n" + "".join(f"  {stage}: {agent}\n" for stage, agent in stages.items())


def test_search_may_list_several_agents(tmp_path: Path, registry: AgentRegistry) -> None:
    path = tmp_path / "pipeline.yaml"
    path.write_text(_stages(search="[stub_search, basic_search]"))
    config = PipelineConfig.load(path)
    assert config.agent_names("search") == ("stub_search", "basic_search")
    assert config.agent_names("screen") == ("stub_screen",)
    assert check_pipeline(config, registry)["search"] == (StubSearch, BasicSearch)


def test_an_optional_stage_may_be_left_out(registry: AgentRegistry) -> None:
    config = PipelineConfig(stages=STUB_STAGES)
    assert config.agent_names("enrich") == ()
    assert "enrich" not in check_pipeline(config, registry)


def test_every_listed_search_agent_is_checked(registry: AgentRegistry) -> None:
    registry.register(EchoAgent)
    config = PipelineConfig(stages=STUB_STAGES | {"search": ("stub_search", "echo")})
    with pytest.raises(PipelineConfigError, match="agent 'echo' cannot serve stage 'search'"):
        check_pipeline(config, registry)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("stages:\n  search: stub_search\n", "no agent configured for stages: screen"),
        ("stages: {}\nunknown: 1\n", "Extra inputs"),
        ("stages:\n  review: x\n", "Input should be"),
        ("screening:\n  abstract_batch_size: 0\n", "stages"),
        ("stages: [\n", "invalid pipeline config"),
        ("", "stages"),
        (_stages(screen="[stub_screen, stub_screen]"), "stage 'screen' takes one agent"),
        (_stages(search="[]"), "non-empty list of distinct agents"),
        (_stages(search="[stub_search, stub_search]"), "non-empty list of distinct agents"),
    ],
)
def test_invalid_pipeline_config(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "pipeline.yaml"
    path.write_text(content)
    with pytest.raises(PipelineConfigError, match=message):
        PipelineConfig.load(path)


def test_missing_pipeline_config(tmp_path: Path) -> None:
    with pytest.raises(PipelineConfigError, match="invalid pipeline config"):
        PipelineConfig.load(tmp_path / "missing.yaml")


def test_unknown_or_disabled_agent_is_rejected(registry: AgentRegistry) -> None:
    config = PipelineConfig(stages=STUB_STAGES | {"search": "web_search"})
    with pytest.raises(PipelineConfigError, match="stage 'search': unknown agent 'web_search'"):
        check_pipeline(config, registry)

    registry.apply_config(AgentsConfig(disabled=("stub_verify",)))
    with pytest.raises(PipelineConfigError, match="stage 'verify'"):
        check_pipeline(PipelineConfig(stages=STUB_STAGES), registry)


def test_agent_with_wrong_contract_is_rejected(registry: AgentRegistry) -> None:
    registry.register(EchoAgent)
    config = PipelineConfig(stages=STUB_STAGES | {"screen": "echo"})
    with pytest.raises(
        PipelineConfigError,
        match=r"agent 'echo' cannot serve stage 'screen'.*needs ScreenInput -> ScreenOutput",
    ):
        check_pipeline(config, registry)


def test_output_subclass_is_accepted(registry: AgentRegistry) -> None:
    class RichSearchOutput(SearchOutput):
        facets: tuple[str, ...] = ()

    class RichSearch(BaseAgent[SearchInput, RichSearchOutput]):
        name = "rich_search"
        description = "Returns extra fields."

        async def run(self, data: SearchInput) -> RichSearchOutput:
            return RichSearchOutput()

    registry.register(RichSearch)
    resolved = check_pipeline(
        PipelineConfig(stages=STUB_STAGES | {"search": "rich_search"}), registry
    )
    assert resolved["search"] == (RichSearch,)
