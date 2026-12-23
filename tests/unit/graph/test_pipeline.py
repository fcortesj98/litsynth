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
    RegistryError,
    RetrievalError,
    ScreeningCoverageError,
    ScreeningError,
)
from litsynth.core.models import Document, Paper, PaperIds, ResearchBrief
from litsynth.core.settings import Settings
from litsynth.graph import NODE_ORDER, RunState, build_agents, build_graph, run_pipeline
from litsynth.graph.nodes import PipelineNodes
from litsynth.graph.runner import mcp_sources
from litsynth.llm.config import ModelSpec
from litsynth.llm.factory import ModelPricing, ResolvedModel
from litsynth.llm.usage import UsageTracker
from litsynth.sources import McpSourcePool
from litsynth.sources.base import FULLTEXT
from litsynth.testing.embedder import FakeEmbedder
from litsynth.testing.fakes import fake_chat_model, token_usage

REPO_CONFIG = Path(__file__).parents[3] / "config"
BRIEF = ResearchBrief(
    question="How is RAG used in maintenance?", subject="RAG", since=date(2020, 1, 1)
)
SETTINGS = Settings(_env_file=None)
STUB_STAGES = {s.name: f"stub_{s.name}" for s in STAGES if not s.optional}


@pytest.fixture(autouse=True)
def own_data_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs save papers under ``data/``: keep that out of the developer's real registry."""
    monkeypatch.delenv("LITSYNTH_DATA_DIR", raising=False)
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test downloads or runs the real embedding model."""
    monkeypatch.setattr(
        "litsynth.graph.runner.SentenceTransformerEmbedder", lambda config: FakeEmbedder()
    )


def registry_with(*extra: type[Any]) -> AgentRegistry:
    registry = AgentRegistry.from_config(REPO_CONFIG / "agents.yaml")
    for agent_cls in extra:
        registry.register(agent_cls)
    return registry


def config_dir(tmp_path: Path, screening: dict[str, Any] | None = None, **stages: str) -> Path:
    """A config directory using the stubs, with some stages or screening settings replaced."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    for name in ("models.yaml", "agents.yaml", "retrieval.yaml"):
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


# --- memory of earlier runs -----------------------------------------------------------------


class ListSearch(BaseAgent[SearchInput, SearchOutput]):
    name = "list_search"
    description = "Returns the papers a test sets."
    papers: ClassVar[tuple[Paper, ...]] = ()

    async def run(self, data: SearchInput) -> SearchOutput:
        return SearchOutput(papers=self.papers)


class KeyScreen(StubScreen):
    """Records the papers it judges, as (stage, last part of the DOI)."""

    name = "key_screen"
    judged: ClassVar[list[tuple[str, str]]] = []

    async def run(self, data: ScreenInput) -> ScreenOutput:
        type(self).judged += [(data.stage, i.paper.key.rsplit(".", 1)[1]) for i in data.items]
        return await super().run(data)


class FullTextRetrieve(BaseAgent[RetrieveInput, RetrieveOutput]):
    """Finds a full text for every open-access paper, and records what it was asked for."""

    name = "full_text_retrieve"
    description = "Full text for open-access papers."
    asked: ClassVar[list[str]] = []

    async def run(self, data: RetrieveInput) -> RetrieveOutput:
        type(self).asked += [p.key.rsplit(".", 1)[1] for p in data.papers]
        return RetrieveOutput(
            documents=tuple(
                Document(paper_key=p.key, status="full_text", text="Whole text.", route="arxiv")
                for p in data.papers
                if p.is_open_access
            )
        )


async def remembered_run(
    tmp_path: Path,
    papers: tuple[Paper, ...],
    *,
    retrieve: str = "stub_retrieve",
    **options: Any,
) -> tuple[RunState, list[tuple[str, str]]]:
    """One run that finds ``papers``: its state, and what was judged."""
    ListSearch.papers = papers
    KeyScreen.judged = []
    FullTextRetrieve.asked = []
    result = await run_pipeline(
        options.pop("brief", BRIEF),
        settings=SETTINGS,
        config_dir=config_dir(
            tmp_path / "config", search="list_search", screen="key_screen", retrieve=retrieve
        ),
        registry=registry_with(ListSearch, KeyScreen, FullTextRetrieve),
        **options,
    )
    assert result.memory_error is None
    return result.state, KeyScreen.judged


def numbers(keys: Any) -> set[str]:
    return {key.rsplit(".", 1)[1] for key in keys}


async def test_a_second_run_judges_only_new_papers(tmp_path: Path) -> None:
    papers = make_papers(4)
    first, judged = await remembered_run(tmp_path, papers[:3])
    assert judged == [("abstract", n) for n in "012"] + [("full", n) for n in "012"]
    assert first.earlier == frozenset()

    second, judged = await remembered_run(tmp_path, papers[1:])
    assert judged == [("abstract", "3"), ("full", "3")]
    assert numbers(second.earlier) == {"0", "1", "2"}
    # Paper 0 was not found this time, but it is still kept.
    assert numbers(p.key for p in second.papers_with("accepted")) == {"0", "1", "2", "3"}


async def test_a_rejected_paper_is_remembered_but_not_brought_back(tmp_path: Path) -> None:
    old = make_papers(1)[0].model_copy(update={"year": 1990})
    await remembered_run(tmp_path, (old,))
    again, judged = await remembered_run(tmp_path, (old,))
    assert ([d.status for d in again.decisions.values()], judged) == (["rejected"], [])
    without, _ = await remembered_run(tmp_path, ())
    assert without.papers == ()


async def test_full_text_goes_to_papers_not_tried_yet(tmp_path: Path) -> None:
    papers = make_papers(4)
    closed = papers[0].model_copy(update={"is_open_access": False})  # no full text exists
    found = (closed, *papers[1:3])
    first, judged = await remembered_run(tmp_path, found, max_full_text=1)
    assert judged[3:] == []
    assert numbers(first.full_text_tried) == {"0"}

    # A new paper comes first at the same score, then the ones still waiting.
    _, judged = await remembered_run(tmp_path, (*found, papers[3]), max_full_text=1)
    assert judged == [("abstract", "3"), ("full", "3")]
    third, judged = await remembered_run(tmp_path, found, max_full_text=5)
    assert judged == [("full", "1"), ("full", "2")]
    assert numbers(p.key for p in third.papers_with("no_pdf")) == {"0"}


async def test_a_paper_is_judged_again_once_it_has_an_abstract(tmp_path: Path) -> None:
    paper = make_papers(1)[0]
    bare = paper.model_copy(update={"abstract": None})
    first, _ = await remembered_run(tmp_path, (bare,))
    assert [d.status for d in first.decisions.values()] == ["ambiguous"]
    _, judged = await remembered_run(tmp_path, (bare,))
    assert judged == []
    second, judged = await remembered_run(tmp_path, (paper,))
    assert judged == [("abstract", "0"), ("full", "0")]
    assert [d.status for d in second.decisions.values()] == ["accepted"]


async def test_fresh_judges_everything_again(tmp_path: Path) -> None:
    papers = make_papers(2)
    await remembered_run(tmp_path, papers)
    state, judged = await remembered_run(tmp_path, papers[1:], fresh=True)
    assert sorted(judged) == [("abstract", "0"), ("abstract", "1"), ("full", "0"), ("full", "1")]
    assert numbers(state.earlier) == {"0", "1"}


async def test_another_brief_shares_nothing(tmp_path: Path) -> None:
    await remembered_run(tmp_path, make_papers(1))
    other = BRIEF.model_copy(update={"domain": "aviation"})
    state, judged = await remembered_run(tmp_path, make_papers(1), brief=other)
    assert (len(judged), state.earlier) == (2, frozenset())


async def test_a_run_continues_after_a_budget_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = fake_chat_model(["ok"] * 50, usage=token_usage(1_000, 1_000))
    monkeypatch.setattr(
        "litsynth.graph.runner.build_chat_model",
        lambda spec, settings: ResolvedModel(llm, spec, "fake-model", PRICED),
    )
    config = config_dir(
        tmp_path / "config",
        {"abstract_batch_size": 1, "full_batch_size": 1, "concurrent_batches": 1},
        search="many_search",
        screen="fake_llm_screen",
    )

    async def run_with_cap(cap: str) -> Any:
        return await run_pipeline(
            BRIEF,
            settings=Settings(_env_file=None, run_cost_cap_usd=Decimal(cap)),
            config_dir=config,
            registry=registry_with(ManySearch, FakeLlmScreen),
        )

    stopped = await run_with_cap("0.005")  # $0.002 per paper: three abstracts
    assert stopped.stopped is not None
    assert [d.status for d in stopped.state.decisions.values()] == ["shortlisted"] * 3
    finished = await run_with_cap("1")
    assert finished.usage.agents["fake_llm_screen"].calls == 4 + 7  # abstracts left, full texts
    assert len(finished.state.papers_with("accepted")) == 7
    assert finished.state.earlier == frozenset()  # the stopped run never reported them


async def test_stub_runs_are_not_saved(tmp_path: Path) -> None:
    await run_pipeline(BRIEF, settings=SETTINGS, config_dir=config_dir(tmp_path / "config"))
    assert not SETTINGS.registry_path.exists()


async def test_an_unreadable_registry_stops_the_run_first(tmp_path: Path) -> None:
    SETTINGS.registry_path.parent.mkdir()
    SETTINGS.registry_path.write_bytes(b"not a database " * 100)
    with pytest.raises(RegistryError, match="cannot open"):
        await remembered_run(tmp_path, make_papers(1))
    assert KeyScreen.judged == []


async def test_a_failed_save_keeps_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: Any) -> None:
        raise RegistryError("disk full")

    monkeypatch.setattr("litsynth.graph.runner.BriefMemory.save", fail)
    config = config_dir(tmp_path / "config", search="many_search", screen="recording_screen")
    result = await run_pipeline(
        BRIEF,
        settings=SETTINGS,
        config_dir=config,
        registry=registry_with(ManySearch, RecordingScreen),
    )
    assert result.memory_error == "disk full"
    assert result.state.report is not None


class HistorySearch(ListSearch):
    """Runs one new query per run, and records the earlier ones it was given."""

    name = "history_search"
    given: ClassVar[list[dict[str, tuple[str, ...]]]] = []

    async def run(self, data: SearchInput) -> SearchOutput:
        type(self).given.append(data.earlier_queries)
        return SearchOutput(papers=make_papers(1), queries=(f"q{len(self.given)}",))


@pytest.mark.parametrize("search", ["history_search", "[history_search, list_search]"])
async def test_earlier_queries_reach_the_search_agents(tmp_path: Path, search: str) -> None:
    HistorySearch.given = []
    ListSearch.papers = ()
    config = config_dir(tmp_path / "config", search=search, screen="key_screen")
    for _ in range(3):
        await run_pipeline(
            BRIEF,
            settings=SETTINGS,
            config_dir=config,
            registry=registry_with(HistorySearch, ListSearch, KeyScreen),
        )
    assert [g.get("history_search", ()) for g in HistorySearch.given] == [(), ("q1",), ("q1", "q2")]


# --- saved full texts -----------------------------------------------------------------------


async def text_run(tmp_path: Path, papers: tuple[Paper, ...], **options: Any) -> RunState:
    state, _ = await remembered_run(tmp_path, papers, retrieve="full_text_retrieve", **options)
    return state


async def test_a_full_text_is_fetched_once(tmp_path: Path) -> None:
    papers = make_papers(3)
    first = await text_run(tmp_path, papers[:2])
    assert (FullTextRetrieve.asked, first.saved_texts) == (["0", "1"], frozenset())

    second = await text_run(tmp_path, papers)
    assert FullTextRetrieve.asked == ["2"]
    assert numbers(second.saved_texts) == {"0", "1"}
    # The papers accepted earlier are extracted from their text, not from their abstract.
    assert {d.route for d in second.documents} == {"arxiv"}
    assert len(second.documents) == 3

    third = await text_run(tmp_path, papers)
    assert (FullTextRetrieve.asked, len(third.documents)) == ([], 3)


async def test_saved_texts_are_used_for_another_brief_and_with_fresh(tmp_path: Path) -> None:
    papers = make_papers(2)
    await text_run(tmp_path, papers)
    for options in ({"fresh": True}, {"brief": BRIEF.model_copy(update={"domain": "aviation"})}):
        state = await text_run(tmp_path, papers, **options)
        assert FullTextRetrieve.asked == []
        assert KeyScreen.judged == [("abstract", n) for n in "01"] + [("full", n) for n in "01"]
        assert len(state.papers_with("accepted")) == 2


async def test_accepted_papers_without_a_saved_text_take_the_room_left(tmp_path: Path) -> None:
    papers = make_papers(5)
    await remembered_run(tmp_path, papers[:3])  # accepted, but the stub's texts are not saved
    state = await text_run(tmp_path, papers, max_full_text=3)
    assert FullTextRetrieve.asked == ["3", "4", "0"]
    assert KeyScreen.judged == [("abstract", n) for n in "34"] + [("full", n) for n in "34"]
    assert len(state.papers_with("accepted")) == 5
    assert Counter(d.status for d in state.documents) == {"full_text": 3, "abstract_only": 2}


async def test_a_text_saved_for_another_brief_settles_a_paper_without_one(tmp_path: Path) -> None:
    paper = make_papers(1)[0]
    closed = paper.model_copy(update={"is_open_access": False})
    first = await text_run(tmp_path, (closed,))
    assert len(first.papers_with("no_pdf")) == 1
    await text_run(tmp_path, (paper,), brief=BRIEF.model_copy(update={"domain": "aviation"}))
    state = await text_run(tmp_path, (closed,))
    assert (FullTextRetrieve.asked, KeyScreen.judged) == ([], [("full", "0")])
    assert len(state.papers_with("accepted")) == 1


async def test_texts_that_cannot_be_saved_are_still_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: Any) -> None:
        raise RegistryError("disk full")

    monkeypatch.setattr("litsynth.graph.runner.BriefMemory.save_texts", fail)
    state = await text_run(tmp_path, make_papers(1))
    assert state.retrieve_notes == ("the full texts were not saved for later runs: disk full",)
    assert [d.status for d in state.documents] == ["full_text"]


# --- excerpts of the full texts -------------------------------------------------------------


class LongTextRetrieve(BaseAgent[RetrieveInput, RetrieveOutput]):
    name = "long_text_retrieve"
    description = "A long text whose middle answers the brief."

    async def run(self, data: RetrieveInput) -> RetrieveOutput:
        filler = "Nothing to see here at all. " * 600
        text = f"{filler}\n\nRAG is used in maintenance to find manuals.\n\n{filler}".strip()
        return RetrieveOutput(
            documents=tuple(
                Document(paper_key=p.key, status="full_text", text=text, route="arxiv")
                for p in data.papers
            )
        )


class ReadingScreen(StubScreen):
    name = "reading_screen"
    read: ClassVar[list[str | None]] = []

    async def run(self, data: ScreenInput) -> ScreenOutput:
        if data.stage == "full":
            type(self).read += [item.text for item in data.items]
        return await super().run(data)


async def excerpt_run(tmp_path: Path) -> RunState:
    ListSearch.papers = make_papers(2)
    ReadingScreen.read = []
    result = await run_pipeline(
        BRIEF,
        settings=SETTINGS,
        config_dir=config_dir(
            tmp_path / "config",
            search="list_search",
            screen="reading_screen",
            retrieve="long_text_retrieve",
        ),
        registry=registry_with(ListSearch, ReadingScreen, LongTextRetrieve),
    )
    return result.state


async def test_the_full_text_pass_reads_the_closest_passages(tmp_path: Path) -> None:
    state = await excerpt_run(tmp_path)
    assert len(ReadingScreen.read) == 2
    for text in ReadingScreen.read:
        assert text is not None
        assert "RAG is used in maintenance to find manuals." in text
        assert len(text) <= 12_000
    assert state.index_notes == ()
    assert SETTINGS.passages_path.exists()
    # The documents keep the whole text for the later stages.
    assert all(len(d.text or "") > 30_000 for d in state.documents)


async def test_without_an_index_the_run_goes_on_with_the_whole_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: Any) -> None:
        raise RetrievalError("no model")

    monkeypatch.setattr("litsynth.graph.runner.open_index", fail)
    state = await excerpt_run(tmp_path)
    assert state.index_notes == ("screened on the start and end of each text: no model",)
    assert [len(text or "") > 30_000 for text in ReadingScreen.read] == [True, True]
    assert len(state.papers_with("accepted")) == 2


async def test_an_invalid_retrieval_config_stops_the_run_first(tmp_path: Path) -> None:
    config = config_dir(tmp_path / "config", search="list_search", screen="key_screen")
    (config / "retrieval.yaml").write_text("unknown: 1")
    with pytest.raises(RetrievalError, match="invalid retrieval config"):
        await run_pipeline(
            BRIEF,
            settings=SETTINGS,
            config_dir=config,
            registry=registry_with(ListSearch, KeyScreen),
        )
    assert not SETTINGS.registry_path.exists()
