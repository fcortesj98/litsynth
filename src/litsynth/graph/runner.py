"""Run the pipeline for one research brief.

`run_pipeline` loads the configuration, builds one agent per stage (with a chat model and a
usage handler only for agents that need an LLM), runs the graph and returns the final state
with the run's usage report.
"""

import asyncio
from collections.abc import Collection
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from pathlib import Path

from litsynth.agents.base import Agent, AgentDeps
from litsynth.agents.pipeline import PipelineConfig, check_pipeline
from litsynth.agents.registry import AgentRegistry
from litsynth.agents.search_group import SearchGroup
from litsynth.agents.stages import DEFAULT_MAX_RESULTS, StageName
from litsynth.core.errors import RegistryError
from litsynth.core.models import ResearchBrief
from litsynth.core.settings import Settings
from litsynth.graph.builder import build_graph
from litsynth.graph.state import RunState, StopReason
from litsynth.llm.config import ModelsConfig
from litsynth.llm.factory import build_chat_model
from litsynth.llm.usage import UsageReport, UsageTracker
from litsynth.retrieval.config import RetrievalConfig
from litsynth.retrieval.embedder import SentenceTransformerEmbedder
from litsynth.retrieval.excerpts import ExcerptMaker
from litsynth.retrieval.index import open_index
from litsynth.sources.base import PoolKind, SourcePool, SourcePoolFactory
from litsynth.sources.config import SourcesConfig
from litsynth.sources.mcp import McpSourcePool
from litsynth.storage.memory import BriefMemory
from litsynth.storage.registry import PaperRegistry


@dataclass(frozen=True, slots=True)
class RunResult:
    state: RunState
    usage: UsageReport
    #: Why the run could not be saved for later runs, if it could not.
    memory_error: str | None = None

    @property
    def stopped(self) -> StopReason | None:
        return self.state.stopped


def mcp_sources(path: Path, save_path: Path) -> SourcePoolFactory:
    """Opens the MCP sources or routes of ``path``; the file is read only when a pool opens.

    Full-text routes save downloaded PDFs in ``save_path``.
    """

    def open_pool(kinds: Collection[PoolKind]) -> AbstractAsyncContextManager[SourcePool]:
        return McpSourcePool(SourcesConfig.load(path), kinds=kinds, save_path=save_path)

    return open_pool


def build_agents(
    pipeline: PipelineConfig,
    registry: AgentRegistry,
    settings: Settings,
    tracker: UsageTracker,
    models_path: Path,
    sources: SourcePoolFactory | None = None,
) -> dict[StageName, Agent]:
    """One agent per stage (a `SearchGroup` when ``search`` lists several).

    Models are configured only for agents that need an LLM.
    """
    classes = check_pipeline(pipeline, registry)
    models: ModelsConfig | None = None
    agents: dict[StageName, Agent] = {}
    for stage, stage_classes in classes.items():
        built: list[Agent] = []
        for agent_cls in stage_classes:
            deps = AgentDeps(settings=settings, sources=sources)
            if agent_cls.needs_llm:
                models = models or ModelsConfig.load(models_path)
                resolved = build_chat_model(models.spec_for(agent_cls.name), settings)
                deps = AgentDeps(
                    settings=settings,
                    llm=resolved.chat_model,
                    callbacks=(tracker.handler(agent_cls.name, resolved.pricing),),
                    sources=sources,
                )
            built.append(registry.build(agent_cls.name, deps))
        agents[stage] = built[0] if len(built) == 1 else SearchGroup(built)
    return agents


async def run_pipeline(
    brief: ResearchBrief,
    *,
    settings: Settings,
    config_dir: Path = Path("config"),
    max_results: int = DEFAULT_MAX_RESULTS,
    max_full_text: int | None = None,
    fresh: bool = False,
    registry: AgentRegistry | None = None,
) -> RunResult:
    """Run every stage for ``brief``; a budget stop returns the partial results.

    ``registry`` defaults to the installed agents filtered by ``config_dir/agents.yaml``.
    ``max_full_text`` overrides the value in ``config_dir/pipeline.yaml``.

    Papers judged by earlier runs for the same brief keep their decision, unless ``fresh``. The
    run is saved for later ones, also after a budget stop. Runs that search or screen with a
    stub agent neither read nor save anything, so made-up results never reach a real run.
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
    agents = build_agents(
        pipeline,
        registry,
        settings,
        tracker,
        config_dir / "models.yaml",
        mcp_sources(config_dir / "sources.yaml", settings.data_dir / "fulltext"),
    )
    start = RunState(brief=brief, max_results=max_results)
    if _uses_stubs(pipeline):
        final = await build_graph(agents, pipeline.screening).ainvoke(start)
        return RunResult(state=RunState.model_validate(final), usage=tracker.summary())

    retrieval = RetrievalConfig.load(config_dir / "retrieval.yaml")
    embedder = SentenceTransformerEmbedder(retrieval.embedding)
    memory_error: str | None = None
    with PaperRegistry(settings.registry_path) as papers:
        memory = BriefMemory(papers, brief, fresh=fresh)
        excerpts = ExcerptMaker(
            papers, lambda: open_index(papers, settings.passages_path, embedder, retrieval)
        )
        final = await build_graph(agents, pipeline.screening, memory, excerpts).ainvoke(start)
        state = RunState.model_validate(final)
        try:
            await asyncio.to_thread(
                memory.save,
                state.papers,
                state.decisions,
                state.full_text_tried,
                state.queries_by_agent,
            )
        except RegistryError as error:  # the report must not be lost
            memory_error = str(error)
    return RunResult(state=state, usage=tracker.summary(), memory_error=memory_error)


def _uses_stubs(pipeline: PipelineConfig) -> bool:
    names = (*pipeline.agent_names("search"), *pipeline.agent_names("screen"))
    return any(name.startswith("stub_") for name in names)
