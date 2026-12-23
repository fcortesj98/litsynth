"""The pipeline graph, end to end with stub and fake agents (no network, no real LLM)."""

import asyncio
import json
import shutil
from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, ClassVar

import pytest

from litsynth.agents.base import AgentDeps, BaseAgent
from litsynth.agents.pipeline import PipelineConfig, ScreeningSettings
from litsynth.agents.registry import AgentRegistry
from litsynth.agents.stages import (
    STAGES,
    EnrichInput,
    EnrichOutput,
    RetrieveInput,
    RetrieveOutput,
    ScreenInput,
    ScreenOutput,
    SearchInput,
    SearchOutput,
)
from litsynth.agents.stubs import StubRetrieve, StubScreen
from litsynth.agents.stubs.data import SAMPLE_PAPERS
from litsynth.core.dedupe import deduplicate
from litsynth.core.errors import (
    BudgetExceededError,
    LLMAuthenticationError,
    PipelineConfigError,
    ScreeningCoverageError,
    ScreeningError,
)
from litsynth.core.models import Paper, PaperIds, ResearchBrief
from litsynth.core.settings import Settings
from litsynth.graph import NODE_ORDER, RunState, build_agents, build_graph, run_pipeline
from litsynth.graph.nodes import PipelineNodes
from litsynth.graph.runner import mcp_sources
from litsynth.llm.config import ModelSpec
from litsynth.llm.factory import ModelPricing, ResolvedModel
from litsynth.llm.usage import UsageTracker
from litsynth.sources import McpSourcePool
from litsynth.sources.base import FULLTEXT
from litsynth.testing.fakes import fake_chat_model, token_usage

REPO_CONFIG = Path(__file__).parents[3] / "config"
BRIEF = ResearchBrief(
    question="How is RAG used in maintenance?", subject="RAG", since=date(2020, 1, 1)
)
SETTINGS = Settings(_env_file=None)
STUB_STAGES = {s.name: f"stub_{s.name}" for s in STAGES if not s.optional}


def registry_with(*extra: type[Any]) -> AgentRegistry:
    registry = AgentRegistry.from_config(REPO_CONFIG / "agents.yaml")
    for agent_cls in extra:
        registry.register(agent_cls)
    return registry


def config_dir(tmp_path: Path, screening: dict[str, Any] | None = None, **stages: str) -> Path:
    """A config directory using the stubs, with some stages or screening settings replaced."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    for name in ("models.yaml", "agents.yaml"):
        shutil.copy(REPO_CONFIG / name, tmp_path / name)
    lines = ["stages:"] + [f"  {k}: {v}" for k, v in (STUB_STAGES | stages).items()]
    if screening:
        lines += ["screening:"] + [f"  {k}: {v}" for k, v in screening.items()]
    (tmp_path / "pipeline.yaml").write_text("\n".join(lines) + "\n")
    return tmp_path


def make_papers(n: int) -> tuple[Paper, ...]:
    return tuple(
        Paper(
            ids=PaperIds(doi=f"10.5555/test.{i}"),
            title=f"Distinct paper number {i} on maintenance",
            year=2023,
            abstract=f"Abstract {i}.",
            is_open_access=True,
        )
        for i in range(n)
    )


class ManySearch(BaseAgent[SearchInput, SearchOutput]):
    name = "many_search"
    description = "Returns 7 distinct papers."

    async def run(self, data: SearchInput) -> SearchOutput:
        return SearchOutput(papers=make_papers(7))


class RecordingScreen(StubScreen):
    name = "recording_screen"
    calls: ClassVar[list[tuple[str, int]]] = []

    async def run(self, data: ScreenInput) -> ScreenOutput:
        type(self).calls.append((data.stage, len(data.items)))
        return await super().run(data)


class RecordingRetrieve(StubRetrieve):
    name = "recording_retrieve"
    received: ClassVar[list[int]] = []

    async def run(self, data: RetrieveInput) -> RetrieveOutput:
        type(self).received.append(len(data.papers))
        return await super().run(data)


class DroppingScreen(StubScreen):
    name = "dropping_screen"

    async def run(self, data: ScreenInput) -> ScreenOutput:
        output = await super().run(data)
        return ScreenOutput(judgements=output.judgements[1:])


class FullTextRejectingScreen(StubScreen):
    name = "full_rejecting_screen"

    async def run(self, data: ScreenInput) -> ScreenOutput:
        output = await super().run(data)
        if data.stage == "abstract":
            return output
        return ScreenOutput(
            judgements=tuple(j.model_copy(update={"relevance": 1}) for j in output.judgements)
        )


class FakeLlmScreen(StubScreen):
    """Calls its LLM once per batch, then judges like the stub."""

    name = "fake_llm_screen"
    needs_llm = True

    async def run(self, data: ScreenInput) -> ScreenOutput:
        await self.llm.ainvoke("judge this batch")
        return await super().run(data)


class UnauthorizedScreen(StubScreen):
    name = "unauthorized_screen"

    async def run(self, data: ScreenInput) -> ScreenOutput:
        raise LLMAuthenticationError("HTTP 401")


# --- end to end with the stubs --------------------------------------------------------------


async def test_stub_run_reaches_every_status(tmp_path: Path) -> None:
    result = await run_pipeline(BRIEF, settings=SETTINGS, config_dir=config_dir(tmp_path))
    state = result.state
    assert len(state.candidates) == 5
    assert len(state.papers) == 4  # preprint merged into its published version
    statuses = {key: d.status for key, d in state.decisions.items()}
    assert statuses == {
        "doi:10.5555/litsynth.0001": "accepted",
        "doi:10.5555/litsynth.0002": "no_pdf",
        "doi:10.5555/litsynth.0003": "rejected",
        "doi:10.5555/litsynth.0004": "ambiguous",
    }
    assert state.decisions["doi:10.5555/litsynth.0001"].stage == "full"
    assert state.decisions["doi:10.5555/litsynth.0003"].decided_by == "rules"
    # The no_pdf paper is extracted from its abstract.
    assert [(d.paper_key, d.route) for d in state.documents] == [
        ("doi:10.5555/litsynth.0001", "stub"),
        ("doi:10.5555/litsynth.0002", "abstract"),
    ]
    assert state.report is not None
    assert state.report.cited_paper_keys == (
        "doi:10.5555/litsynth.0001",
        "doi:10.5555/litsynth.0002",
    )
    assert result.stopped is None
    assert result.usage.total.calls == 0


async def test_default_registry_and_max_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir(tmp_path / "config")
    monkeypatch.chdir(tmp_path)
    result = await run_pipeline(BRIEF, settings=SETTINGS, max_results=1)
    assert len(result.state.candidates) == 1


# --- missing abstracts ----------------------------------------------------------------------


class NoAbstractSearch(BaseAgent[SearchInput, SearchOutput]):
    name = "no_abstract_search"
    description = "4 papers: one with an abstract, two without, and one the pre-filter rejects."

    async def run(self, data: SearchInput) -> SearchOutput:
        first, *others = make_papers(4)
        bare = [p.model_copy(update={"abstract": None}) for p in others]
        bare[2] = bare[2].model_copy(update={"year": 1990})
        return SearchOutput(papers=(first, *bare))


class FakeEnrich(BaseAgent[EnrichInput, EnrichOutput]):
    name = "fake_enrich"
    description = "Finds one abstract, and answers for a paper it was not asked about."
    asked: ClassVar[list[str]] = []

    async def run(self, data: EnrichInput) -> EnrichOutput:
        type(self).asked = [p.key for p in data.papers]
        return EnrichOutput(
            abstracts={"doi:10.5555/test.1": "Found.", "doi:10.5555/test.0": "Not asked."},
            notes=("a lookup: down",),
        )


async def test_missing_abstracts_are_filled_before_screening(tmp_path: Path) -> None:
    config = config_dir(tmp_path, search="no_abstract_search", enrich="fake_enrich")
    result = await run_pipeline(
        BRIEF,
        settings=SETTINGS,
        config_dir=config,
        registry=registry_with(NoAbstractSearch, FakeEnrich),
    )
    assert FakeEnrich.asked == ["doi:10.5555/test.1", "doi:10.5555/test.2"]
    assert [p.abstract for p in result.state.papers] == ["Abstract 0.", "Found.", None, None]
    assert result.state.enrich_notes == (
        "a lookup: down",
        "1 of 2 missing abstracts found; screened without one: 1",
    )


async def test_without_the_enrich_stage_missing_abstracts_are_still_counted(
    tmp_path: Path,
) -> None:
    config = config_dir(tmp_path, search="no_abstract_search")
    result = await run_pipeline(
        BRIEF, settings=SETTINGS, config_dir=config, registry=registry_with(NoAbstractSearch)
    )
    assert result.state.enrich_notes == ("0 of 2 missing abstracts found; screened without one: 2",)


async def test_nothing_missing_needs_no_lookup(tmp_path: Path) -> None:
    FakeEnrich.asked = []
    config = config_dir(tmp_path, search="many_search", enrich="fake_enrich")
    result = await run_pipeline(
        BRIEF,
        settings=SETTINGS,
        config_dir=config,
        registry=registry_with(ManySearch, FakeEnrich),
    )
    assert (FakeEnrich.asked, result.state.enrich_notes) == ([], ())


# --- batching and the shortlist -------------------------------------------------------------


async def test_batches_and_shortlist_cap(tmp_path: Path) -> None:
    RecordingScreen.calls.clear()
    RecordingRetrieve.received.clear()
    config = config_dir(
        tmp_path,
        {"abstract_batch_size": 3, "full_batch_size": 2},
        search="many_search",
        screen="recording_screen",
        retrieve="recording_retrieve",
    )
    registry = registry_with(ManySearch, RecordingScreen, RecordingRetrieve)
    result = await run_pipeline(
        BRIEF, settings=SETTINGS, config_dir=config, registry=registry, max_full_text=5
    )
    assert RecordingScreen.calls == [
        ("abstract", 3),
        ("abstract", 3),
        ("abstract", 1),
        ("full", 2),
        ("full", 2),
        ("full", 1),
    ]
    assert RecordingRetrieve.received == [5]
    statuses = [d.status for d in result.state.decisions.values()]
    assert (statuses.count("accepted"), statuses.count("no_pdf")) == (5, 2)


async def test_nothing_shortlisted_skips_retrieval(tmp_path: Path) -> None:
    RecordingRetrieve.received.clear()
    config = config_dir(tmp_path, retrieve="recording_retrieve")
    brief = BRIEF.model_copy(update={"since": date(2030, 1, 1)})  # pre-filter rejects all
    result = await run_pipeline(
        brief, settings=SETTINGS, config_dir=config, registry=registry_with(RecordingRetrieve)
    )
    assert RecordingRetrieve.received == []
    assert {d.status for d in result.state.decisions.values()} == {"rejected"}
    assert result.state.report is not None
    assert result.state.report.sections == ()


async def test_full_text_pass_can_reject(tmp_path: Path) -> None:
    config = config_dir(tmp_path, screen="full_rejecting_screen")
    result = await run_pipeline(
        BRIEF, settings=SETTINGS, config_dir=config, registry=registry_with(FullTextRejectingScreen)
    )
    published = result.state.decisions["doi:10.5555/litsynth.0001"]
    assert (published.status, published.stage) == ("rejected", "full")


class WebSearch(BaseAgent[SearchInput, SearchOutput]):
    name = "web_search"
    description = "Finds one new page and one paper the stub search also finds."

    async def run(self, data: SearchInput) -> SearchOutput:
        page = Paper(title="A maintenance web page", url="https://example.org/page", year=2024)
        return SearchOutput(papers=(page, SAMPLE_PAPERS[0]), queries=("rag maintenance report",))


async def test_several_search_agents_are_merged(tmp_path: Path) -> None:
    config = config_dir(tmp_path, search="[stub_search, web_search]")
    result = await run_pipeline(
        BRIEF, settings=SETTINGS, config_dir=config, registry=registry_with(WebSearch)
    )
    state = result.state
    assert len(state.candidates) == len(SAMPLE_PAPERS) + 2
    assert len(state.papers) == len(deduplicate(SAMPLE_PAPERS)) + 1  # shared paper merged
    assert state.search_queries == ("web_search: rag maintenance report",)


async def test_extra_generic_subjects_from_config(tmp_path: Path) -> None:
    config = config_dir(tmp_path, {"extra_generic_subjects": "[rag]"})
    result = await run_pipeline(BRIEF, settings=SETTINGS, config_dir=config)
    decision = result.state.decisions["doi:10.5555/litsynth.0001"]
    assert decision.subjects == ("rag",)  # dropped, then restored from the brief's subject
    assert "dropped generic subjects: rag" in decision.notes


# --- failures -------------------------------------------------------------------------------


async def test_coverage_failure_fails_the_run(tmp_path: Path) -> None:
    config = config_dir(tmp_path, screen="dropping_screen")
    with pytest.raises(ScreeningCoverageError, match="missing"):
        await run_pipeline(
            BRIEF, settings=SETTINGS, config_dir=config, registry=registry_with(DroppingScreen)
        )


async def test_authentication_error_propagates(tmp_path: Path) -> None:
    config = config_dir(tmp_path, screen="unauthorized_screen")
    with pytest.raises(LLMAuthenticationError, match="LLM_API_KEY"):
        await run_pipeline(
            BRIEF, settings=SETTINGS, config_dir=config, registry=registry_with(UnauthorizedScreen)
        )


async def test_invalid_pipeline_fails_before_running(tmp_path: Path) -> None:
    config = config_dir(tmp_path, screen="no_such_agent")
    with pytest.raises(PipelineConfigError, match="stage 'screen'"):
        await run_pipeline(BRIEF, settings=SETTINGS, config_dir=config)


# --- budget ---------------------------------------------------------------------------------

PRICED = ModelPricing(input_per_mtok=Decimal(1), output_per_mtok=Decimal(1))


async def test_budget_stop_keeps_partial_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each screening batch costs $0.002 against a $0.001 cap: the second batch is refused."""
    llm = fake_chat_model(["ok"] * 10, usage=token_usage(1_000, 1_000))

    def fake_build(spec: ModelSpec, settings: Settings) -> ResolvedModel:
        return ResolvedModel(llm, spec, "fake-model", PRICED)

    monkeypatch.setattr("litsynth.graph.runner.build_chat_model", fake_build)
    config = config_dir(
        tmp_path, {"abstract_batch_size": 1, "concurrent_batches": 1}, screen="fake_llm_screen"
    )
    settings = Settings(_env_file=None, run_cost_cap_usd=Decimal("0.001"))
    result = await run_pipeline(
        BRIEF, settings=settings, config_dir=config, registry=registry_with(FakeLlmScreen)
    )

    assert result.stopped is not None
    assert result.stopped.node == "screen_abstract"
    assert "Per-run cost cap of $0.001 reached" in result.stopped.message
    decisions = result.state.decisions
    assert decisions["doi:10.5555/litsynth.0003"].decided_by == "rules"  # pre-filter kept
    assert decisions["doi:10.5555/litsynth.0001"].status == "shortlisted"  # first batch kept
    assert len(decisions) == 2  # nothing after the refused batch
    assert result.state.report is None
    assert result.usage.agents["fake_llm_screen"].calls == 1
    assert result.usage.total.cost_usd == Decimal("0.002")


class SlowScreen(StubScreen):
    """One paper per batch. Later batches finish first; ``errors`` maps a paper to its failure."""

    def __init__(self, errors: dict[str, Exception] | None = None) -> None:
        super().__init__(AgentDeps(settings=SETTINGS))
        self.errors = errors or {}
        self.started: list[str] = []
        self.running = self.most = 0

    async def run(self, data: ScreenInput) -> ScreenOutput:
        key = data.items[0].paper.key
        self.started.append(key)
        self.running += 1
        self.most = max(self.most, self.running)
        try:
            await asyncio.sleep(0)  # lets the other free slots start their batch
            if key in self.errors:
                raise self.errors[key]
            await asyncio.sleep(0.02 / len(self.started))
            return await super().run(data)
        finally:
            self.running -= 1


async def screen_papers(agent: SlowScreen, papers: tuple[Paper, ...], concurrent: int) -> Any:
    settings = ScreeningSettings(abstract_batch_size=1, concurrent_batches=concurrent)
    node = PipelineNodes({"screen": agent}, settings).all()["screen_abstract"]
    return await node(RunState(brief=BRIEF, papers=papers))


@pytest.mark.parametrize("concurrent", [1, 3])
async def test_batches_run_in_parallel_up_to_the_limit_and_keep_their_order(
    concurrent: int,
) -> None:
    papers = make_papers(8)
    agent = SlowScreen()
    update = await screen_papers(agent, papers, concurrent)
    assert agent.most == concurrent
    assert list(update["decisions"]) == [p.key for p in papers]
    assert "stopped" not in update


async def test_a_budget_stop_keeps_running_batches_and_starts_no_more() -> None:
    papers = make_papers(8)
    keys = [p.key for p in papers]
    agent = SlowScreen({keys[1]: BudgetExceededError(Decimal(1), Decimal(1), "screen")})
    update = await screen_papers(agent, papers, 3)
    assert agent.started == keys[:3]
    assert list(update["decisions"]) == [keys[0], keys[2]]  # sent before the stop, and kept
    assert update["stopped"].node == "screen_abstract"


async def test_a_failed_batch_is_raised_even_after_a_budget_stop() -> None:
    papers = make_papers(8)
    keys = [p.key for p in papers]
    budget = BudgetExceededError(Decimal(1), Decimal(1), "screen")
    agent = SlowScreen({keys[0]: budget, keys[1]: ScreeningError("unusable")})
    with pytest.raises(ScreeningError, match="unusable"):
        await screen_papers(agent, papers, 2)
    assert agent.started == keys[:2]


def test_agents_receive_the_mcp_sources_of_the_config_dir() -> None:
    sources = mcp_sources(REPO_CONFIG / "sources.yaml", Path("downloads"))
    agents = build_agents(
        PipelineConfig(stages=STUB_STAGES),
        registry_with(),
        SETTINGS,
        UsageTracker(cap_usd=Decimal(1)),
        REPO_CONFIG / "models.yaml",
        sources,
    )
    assert all(agent.deps.sources is sources for agent in agents.values())  # type: ignore[attr-defined]
    pool = sources(FULLTEXT)  # reads sources.yaml; starts no server until entered
    assert isinstance(pool, McpSourcePool)
    assert "openalex" in pool.config.sources
    assert pool.kinds == {"fulltext"}
    assert pool.save_path == Path("downloads").resolve()


async def test_a_stop_in_the_first_node_ends_the_run() -> None:
    """The stop check after a node routes straight to the end."""

    class Raiser(BaseAgent[SearchInput, SearchOutput]):
        name = "raiser"
        description = "Refused by the budget."

        async def run(self, data: SearchInput) -> SearchOutput:
            raise BudgetExceededError(Decimal(0), Decimal(0), "raiser")

    agents = build_agents(
        PipelineConfig(stages=STUB_STAGES),
        registry_with(),
        SETTINGS,
        UsageTracker(cap_usd=Decimal(1)),
        REPO_CONFIG / "models.yaml",
    )
    agents["search"] = Raiser(AgentDeps(settings=SETTINGS))
    graph = build_graph(agents, ScreeningSettings())
    final = RunState.model_validate(await graph.ainvoke(RunState(brief=BRIEF)))
    assert final.stopped is not None
    assert final.stopped.node == "search"
    assert (final.candidates, final.papers, final.report) == ((), (), None)
    assert NODE_ORDER[0] == "search"


async def test_llm_screen_statuses_come_from_the_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real `llm_screen` agent with scripted answers: one abstract batch, one full batch."""
    yes = {
        "central_subject": "yes",
        "research_document": "yes",
        "verifiable_contribution": "yes",
        "domain_match": "yes",
    }

    def decision(label: str, relevance: int, **conditions: str) -> dict[str, Any]:
        return {
            "key": label,
            "type": "paper",
            "subjects": ["rag"],
            "relevance": relevance,
            "conditions": yes | conditions,
            "reason": "Scripted.",
        }

    abstract = [
        decision("D1", 5),
        decision("D2", 4),
        decision("D3", 3),
        decision("D4", 2),
        decision("D5", 1),
        decision("D6", 3, central_subject="unclear"),
        decision("D7", 4, domain_match="no"),
    ]
    full = [decision("D1", 5), decision("D2", 4), decision("D3", 1)]
    answers = [json.dumps({"decisions": abstract}), json.dumps({"decisions": full})]
    llm = fake_chat_model(answers, usage=token_usage(100, 50))

    def fake_build(spec: ModelSpec, settings: Settings) -> ResolvedModel:
        return ResolvedModel(llm, spec, "fake-model", PRICED)

    monkeypatch.setattr("litsynth.graph.runner.build_chat_model", fake_build)
    config = config_dir(
        tmp_path,
        {"abstract_batch_size": 7, "full_batch_size": 3},
        search="many_search",
        screen="llm_screen",
    )
    result = await run_pipeline(
        BRIEF, settings=SETTINGS, config_dir=config, registry=registry_with(ManySearch)
    )

    statuses = Counter(d.status for d in result.state.decisions.values())
    assert statuses == {"accepted": 2, "ambiguous": 2, "rejected": 3}
    overrides = {o for d in result.state.decisions.values() for o in d.overrides}
    assert overrides == {
        "centrality of the subject is unclear",
        "condition not met: domain_match",
    }
    assert result.usage.agents["llm_screen"].calls == 2
