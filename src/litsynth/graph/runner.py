"""Run the pipeline for one research brief.

`run_pipeline` loads the configuration, builds one agent per stage (with a chat model and a
usage handler only for agents that need an LLM), runs the graph and returns the final state
with the run's usage report.
"""

from dataclasses import dataclass
from pathlib import Path

from litsynth.agents.base import Agent, AgentDeps
from litsynth.agents.pipeline import PipelineConfig, check_pipeline
from litsynth.agents.registry import AgentRegistry
from litsynth.agents.stages import StageName
from litsynth.core.models import ResearchBrief
from litsynth.core.settings import Settings
from litsynth.graph.builder import build_graph
from litsynth.graph.state import RunState, StopReason
from litsynth.llm.config import ModelsConfig
from litsynth.llm.factory import build_chat_model
from litsynth.llm.usage import UsageReport, UsageTracker


@dataclass(frozen=True, slots=True)
class RunResult:
    state: RunState
    usage: UsageReport

    @property
    def stopped(self) -> StopReason | None:
        return self.state.stopped


def build_agents(
    pipeline: PipelineConfig,
    registry: AgentRegistry,
    settings: Settings,
    tracker: UsageTracker,
    models_path: Path,
) -> dict[StageName, Agent]:
    """One agent per stage. Models are configured only for agents that need an LLM."""
    classes = check_pipeline(pipeline, registry)
    models: ModelsConfig | None = None
    agents: dict[StageName, Agent] = {}
    for stage, agent_cls in classes.items():
        deps = AgentDeps(settings=settings)
        if agent_cls.needs_llm:
            models = models or ModelsConfig.load(models_path)
            resolved = build_chat_model(models.spec_for(agent_cls.name), settings)
            deps = AgentDeps(
                settings=settings,
                llm=resolved.chat_model,
                callbacks=(tracker.handler(agent_cls.name, resolved.pricing),),
            )
        agents[stage] = registry.build(agent_cls.name, deps)
    return agents


async def run_pipeline(
    brief: ResearchBrief,
    *,
    settings: Settings,
    config_dir: Path = Path("config"),
    max_results: int = 50,
    max_full_text: int | None = None,
    registry: AgentRegistry | None = None,
) -> RunResult:
    """Run every stage for ``brief``; a budget stop returns the partial results.

    ``registry`` defaults to the installed agents filtered by ``config_dir/agents.yaml``.
    ``max_full_text`` overrides the value in ``config_dir/pipeline.yaml``.
    """
    pipeline = PipelineConfig.load(config_dir / "pipeline.yaml")
    if max_full_text is not None:
        pipeline = pipeline.model_copy(
            update={
                "screening": pipeline.screening.model_copy(update={"max_full_text": max_full_text})
            }
        )
    if registry is None:
        registry = AgentRegistry.from_config(config_dir / "agents.yaml")
    tracker = UsageTracker(cap_usd=settings.run_cost_cap_usd)
    agents = build_agents(pipeline, registry, settings, tracker, config_dir / "models.yaml")
    graph = build_graph(agents, pipeline.screening)
    final = await graph.ainvoke(RunState(brief=brief, max_results=max_results))
    return RunResult(state=RunState.model_validate(final), usage=tracker.summary())
