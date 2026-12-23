"""The command line, end to end with the stub agents (no network, no LLM)."""

import re
import shutil
from collections.abc import Callable
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from litsynth.agents.stages import SearchInput
from litsynth.cli import app
from litsynth.core.errors import (
    LLMAuthenticationError,
    LLMConfigError,
    PipelineConfigError,
    ScreeningCoverageError,
    ScreeningError,
    SearchError,
    SourceConfigError,
)
from litsynth.core.models import Author, Document, Paper, ParsedText, ResearchBrief
from litsynth.graph.runner import RunResult
from litsynth.graph.state import RunState, StopReason
from litsynth.llm.usage import AgentUsage, UsageReport
from litsynth.parsing import parse_text
from litsynth.storage.passages import LancePassageStore
from litsynth.storage.registry import PaperRegistry, StoredText
from litsynth.testing.embedder import FakeEmbedder

REPO_CONFIG = Path(__file__).parents[2] / "config"
STUB_CONFIG = Path("config")
runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run from an empty directory, so a developer's .env never leaks into the tests.

    ``./config`` is the repository's configuration with the offline stub search, so no test
    starts a real MCP server (search and retrieve use the stubs).
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LITSYNTH_RUN_COST_CAP_USD", raising=False)
    monkeypatch.delenv("LITSYNTH_DATA_DIR", raising=False)
    # A developer's own brief.yaml must not leak into the tests either.
    shutil.copytree(REPO_CONFIG, STUB_CONFIG, ignore=shutil.ignore_patterns("brief.yaml"))
    pipeline = STUB_CONFIG / "pipeline.yaml"
    text = pipeline.read_text(encoding="utf-8")
    text = re.sub(r"search: \[llm_search, web_research\]", "search: stub_search", text)
    text = re.sub(r"screen: llm_screen", "screen: stub_screen", text)
    pipeline.write_text(re.sub(r"retrieve: mcp_retrieve", "retrieve: stub_retrieve", text))


def invoke(*args: str) -> Any:
    return runner.invoke(app, [args[0], "--config-dir", str(STUB_CONFIG), *args[1:]])


def test_run_writes_report_to_stdout() -> None:
    result = invoke("run", "How is RAG used?", "--subject", "RAG", "--since", "2020-01-01")
    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("# How is RAG used?\n")
    assert "## Papers for human review" in result.stdout
    assert "## References" in result.stdout
    assert "Screening" in result.stderr
    assert "accepted" in result.stderr
    assert "Cap $1.00, remaining $1.0000" in result.stderr


def test_run_writes_report_to_file(tmp_path: Path) -> None:
    out = tmp_path / "reports" / "rag.md"
    result = invoke("run", "q", "--out", str(out), "--cost-cap", "0.25")
    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    assert out.read_text(encoding="utf-8").startswith("# q\n")
    assert "Report written to" in result.stderr
    assert "Cap $0.25" in result.stderr


def capture_run(monkeypatch: pytest.MonkeyPatch, outcome: Callable[[], RunResult]) -> list[Any]:
    calls: list[Any] = []

    async def fake_run(brief: ResearchBrief, **kwargs: Any) -> RunResult:
        calls.append((brief, kwargs))
        return outcome()

    monkeypatch.setattr("litsynth.cli.run_pipeline", fake_run)
    return calls


def test_options_reach_the_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    empty = RunResult(
        RunState(brief=ResearchBrief(question="q")), UsageReport(cap_usd=Decimal(1), agents={})
    )
    calls = capture_run(monkeypatch, lambda: empty)
    result = invoke(
        "run",
        "q",
        "--domain",
        "maintenance",
        "-i",
        "peer reviewed",
        "-i",
        "english",
        "-x",
        "medical",
        "--max-results",
        "7",
        "--max-full-text",
        "0",
        "--fresh",
    )
    assert result.exit_code == 0, result.output
    brief, kwargs = calls[0]
    assert brief.domain == "maintenance"
    assert brief.inclusion == ("peer reviewed", "english")
    assert brief.exclusion == ("medical",)
    assert brief.since is None
    assert (kwargs["max_results"], kwargs["max_full_text"], kwargs["fresh"]) == (7, 0, True)

    assert invoke("run", "q").exit_code == 0
    assert calls[1][1]["fresh"] is False
    assert calls[1][1]["max_results"] == SearchInput(brief=brief).max_results == 100


def test_memory_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    papers = tuple(Paper(title=title) for title in ("One", "Two", "Three"))
    state = RunState(
        brief=ResearchBrief(question="q"), papers=papers, earlier=frozenset({papers[0].key})
    )
    usage = UsageReport(cap_usd=Decimal(1), agents={})
    capture_run(monkeypatch, lambda: RunResult(state, usage, memory_error="disk [full]"))
    result = invoke("run", "q")
    assert result.exit_code == 0, result.output
    assert "Memory: 1 papers from earlier runs, 2 new" in result.stderr
    assert "Not saved for later runs: disk [full]" in result.stderr


BRIEF_YAML = """\
question: From the file?
subject: file subject
domain: file domain
since: 2021-01-01
inclusion: [preprints]
exclusion: [medical]
"""


@pytest.fixture
def briefs(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The (brief, options) pairs that reach a fake pipeline."""
    empty = RunResult(
        RunState(brief=ResearchBrief(question="q")), UsageReport(cap_usd=Decimal(1), agents={})
    )
    return capture_run(monkeypatch, lambda: empty)


def test_brief_yaml_is_used_without_a_question(briefs: list[Any]) -> None:
    (STUB_CONFIG / "brief.yaml").write_text(BRIEF_YAML, encoding="utf-8")
    result = invoke("run")
    assert result.exit_code == 0, result.output
    assert briefs[0][0] == ResearchBrief(
        question="From the file?",
        subject="file subject",
        domain="file domain",
        since=date(2021, 1, 1),
        inclusion=("preprints",),
        exclusion=("medical",),
    )
    assert "Question: From the file?\nSubject: file subject\n" in result.stderr
    assert "Since: 2021-01-01" in result.stderr


def test_options_replace_the_fields_of_a_brief_file(briefs: list[Any], tmp_path: Path) -> None:
    path = tmp_path / "other.yaml"
    path.write_text(BRIEF_YAML, encoding="utf-8")
    result = invoke("run", "--brief", str(path), "--since", "2024-05-01", "-x", "[draft] notes")
    assert result.exit_code == 0, result.output
    brief = briefs[0][0]
    assert (brief.since, brief.exclusion) == (date(2024, 5, 1), ("[draft] notes",))
    assert (brief.subject, brief.inclusion) == ("file subject", ("preprints",))
    assert "Exclude: [draft] notes" in result.stderr


def test_a_question_ignores_brief_yaml(briefs: list[Any]) -> None:
    (STUB_CONFIG / "brief.yaml").write_text(BRIEF_YAML, encoding="utf-8")
    result = invoke("run", "Another topic?")
    assert result.exit_code == 0, result.output
    assert briefs[0][0] == ResearchBrief(question="Another topic?")


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((), "no research question"),
        (("q", "--brief", "other.yaml"), "not both"),
        (("--brief", "missing.yaml"), "cannot read the brief"),
        ((" ",), "invalid brief in the command line"),
    ],
)
def test_brief_errors(briefs: list[Any], args: tuple[str, ...], message: str) -> None:
    result = invoke("run", *args)
    assert result.exit_code == 2
    assert message in " ".join(result.stderr.split())
    assert briefs == []


def test_search_and_retrieve_notes_are_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    def full(key: str, route: str) -> Document:
        return Document(paper_key=key, status="full_text", text="t", route=route)

    state = RunState(
        brief=ResearchBrief(question="q"),
        search_notes=("crossref: timed out after 90 s",),
        enrich_notes=("3 of 5 missing abstracts found; screened without one: 2",),
        search_queries=("rag maintenance", "condition monitoring llm"),
        documents=(
            full("doi:10.5555/a", "arxiv"),
            full("doi:10.5555/b", "pmc_by_pmid"),
            full("doi:10.5555/c", "arxiv"),
            Document(paper_key="doi:10.5555/d", status="abstract_only", text="t", route="abstract"),
        ),
        saved_texts=frozenset({"doi:10.5555/a"}),
        index_notes=("screened on the start and end of each text: [Errno 2]",),
        retrieve_notes=("doi:10.5555/e: open_access_by_doi: no full text",),
    )
    capture_run(monkeypatch, lambda: RunResult(state, UsageReport(cap_usd=Decimal(1), agents={})))
    result = invoke("run", "q")
    assert result.exit_code == 0, result.output
    assert "Search: crossref: timed out after 90 s" in result.stderr
    assert "Abstracts: 3 of 5 missing abstracts found; screened without one: 2" in result.stderr
    assert "Query: rag maintenance\nQuery: condition monitoring llm" in result.stderr
    assert "Full text: 3 papers (arxiv 2, pmc_by_pmid 1), 1 saved by earlier runs" in result.stderr
    assert "No full text: doi:10.5555/e: open_access_by_doi: no full text" in result.stderr
    assert "Passages: screened on the start and end of each text: [Errno 2]" in result.stderr


def test_budget_stop_writes_partial_report(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    stopped = RunState(
        brief=ResearchBrief(question="q"),
        stopped=StopReason(node="screen_abstract", message="Per-run cost cap of $0.01 reached."),
    )
    usage = UsageReport(
        cap_usd=Decimal("0.01"),
        agents={"screening": AgentUsage(calls=2, input_tokens=5_000, cost_usd=Decimal("0.012"))},
    )
    capture_run(monkeypatch, lambda: RunResult(stopped, usage))
    out = tmp_path / "partial.md"
    result = invoke("run", "q", "--out", str(out))
    assert result.exit_code == 3
    assert "The run stopped early" in out.read_text(encoding="utf-8")
    assert "Stopped early:" in result.stderr
    assert "5,000" in result.stderr
    assert "remaining $0.0000" in result.stderr


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (PipelineConfigError("stage 'screen': unknown agent"), 2),
        (LLMConfigError("needs LLM_API_KEY"), 2),
        (LLMAuthenticationError("HTTP 401"), 4),
        (ScreeningCoverageError(["k"], [], []), 5),
        (ScreeningError("unusable answer, even after asking again"), 5),
        (SourceConfigError("invalid sources config"), 2),
        (SearchError("no source could be searched"), 6),
    ],
)
def test_errors_map_to_exit_codes(
    monkeypatch: pytest.MonkeyPatch, error: Exception, code: int
) -> None:
    def fail() -> RunResult:
        raise error

    capture_run(monkeypatch, fail)
    result = invoke("run", "q")
    assert result.exit_code == code
    assert "Error:" in result.stderr
    assert str(error).split()[0] in result.stderr


@pytest.mark.parametrize(
    "args",
    [("--cost-cap", "cheap"), ("--cost-cap", "-1"), ("--cost-cap", "NaN"), ("--since", "2020")],
)
def test_invalid_options(args: tuple[str, ...]) -> None:
    result = invoke("run", "q", *args)
    assert result.exit_code == 2


def test_invalid_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITSYNTH_RUN_COST_CAP_USD", "-5")
    result = invoke("run", "q")
    assert result.exit_code == 2
    assert "invalid settings" in result.stderr


def test_agents_lists_stage_mapping() -> None:
    result = invoke("agents")
    assert result.exit_code == 0, result.output
    assert "stub_screen" in result.stdout
    assert "screen" in result.stdout


def test_agents_reports_disabled_pipeline_agents(tmp_path: Path) -> None:
    (tmp_path / "agents.yaml").write_text("disabled: [stub_verify]\n")
    (tmp_path / "pipeline.yaml").write_text((REPO_CONFIG / "pipeline.yaml").read_text())
    result = runner.invoke(app, ["agents", "--config-dir", str(tmp_path)])
    assert result.exit_code == 2
    assert "not enabled: ['stub_verify']" in result.stderr


def test_agents_with_missing_config(tmp_path: Path) -> None:
    result = runner.invoke(app, ["agents", "--config-dir", str(tmp_path)])
    assert result.exit_code == 2
    assert "Error:" in result.stderr


REGISTRY = Path("data/registry.sqlite3")


def save_texts(**routes: str) -> None:
    """One paper per keyword, titled by it, with a text from the given route."""
    with PaperRegistry(REGISTRY) as registry:
        papers = [Paper(title=title) for title in routes]
        results = registry.record(papers, registry.start_run("q"))
        registry.save_texts(
            {
                r.paper_id: StoredText(ParsedText(text="t" * 1500), routes[r.paper.title])
                for r in results
            }
        )


def test_texts_are_listed_by_route() -> None:
    save_texts(alpha="arxiv", beta="wiley_tdm", gamma="wiley_tdm")
    result = runner.invoke(app, ["texts"])
    assert result.exit_code == 0, result.output
    assert re.search(r"arxiv\W+1\W+1,500", result.stdout)
    assert re.search(r"wiley_tdm\W+2\W+3,000", result.stdout)
    assert "beta" not in result.stdout
    one = runner.invoke(app, ["texts", "--route", "wiley_tdm"])
    assert "- beta\n- gamma\n" in one.stdout
    assert "arxiv" not in one.stdout


def test_texts_are_deleted_after_asking() -> None:
    save_texts(alpha="arxiv", beta="wiley_tdm")
    refused = runner.invoke(app, ["texts", "--delete"], input="n\n")
    assert (refused.exit_code, "Deleted" in refused.stdout) == (1, False)
    one = runner.invoke(app, ["texts", "--route", "wiley_tdm", "--delete"], input="y\n")
    assert "Deleted 1 texts." in one.stdout
    assert "No saved full texts from wiley_tdm." in (
        runner.invoke(app, ["texts", "--route", "wiley_tdm"]).stdout
    )
    assert "Deleted 1 texts." in runner.invoke(app, ["texts", "--delete", "--yes"]).stdout
    assert "No saved full texts." in runner.invoke(app, ["texts"]).stdout


def test_texts_without_a_registry() -> None:
    result = runner.invoke(app, ["texts", "--delete"])
    assert (result.exit_code, result.stdout) == (0, "No saved full texts.\n")
    assert not REGISTRY.exists()


def test_texts_with_an_unreadable_registry() -> None:
    REGISTRY.parent.mkdir()
    REGISTRY.write_bytes(b"not a database " * 100)
    result = runner.invoke(app, ["texts"])
    assert result.exit_code == 2
    assert "cannot open paper registry" in result.stderr


PASSAGES = Path("data/passages")


@pytest.fixture
def two_papers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two saved texts, and a stand-in for the embedding model."""
    monkeypatch.setattr("litsynth.cli.SentenceTransformerEmbedder", lambda config: FakeEmbedder())
    pumps = "--- Page 1 ---\n\n## Methods\n\nPumps vibrate.\n\n"
    pumps += "--- Page 2 ---\n\n## Results\n\nPumps fail."
    papers = {
        Paper(
            title="On [old] pumps", year=2019, authors=(Author(name="Ada L."), Author(name="B. C."))
        ): pumps,
        Paper(title="On ovens", year=2024): "Ovens heat up.",
    }
    with PaperRegistry(REGISTRY) as registry:
        results = registry.record(papers, registry.start_run("q"))
        registry.save_texts(
            {
                r.paper_id: StoredText(parse_text(text), route)
                for r, text, route in zip(
                    results, papers.values(), ("wiley_tdm", "arxiv"), strict=True
                )
            }
        )


@pytest.mark.usefixtures("two_papers")
def test_find_shows_passages_and_where_they_are() -> None:
    result = invoke("find", "pumps fail", "--limit", "1")
    assert result.exit_code == 0, result.output
    assert result.stdout == (
        "1. On [old] pumps (Ada L. et al., 2019)\n"
        "Results | page 2 | rank by meaning 1, keywords 1, metadata 1\n"
        "Pumps fail.\n\n"
    )
    assert "Indexing 1/2: On ovens\nIndexing 2/2: On [old] pumps\n" in result.stderr
    assert "Indexing" not in invoke("find", "ovens").stderr


@pytest.mark.usefixtures("two_papers")
def test_find_filters() -> None:
    assert "On ovens" not in invoke("find", "heat", "--paper", "PUMPS").stdout
    assert "pumps" not in invoke("find", "heat", "--since", "2020").stdout
    assert "Pumps vibrate." in invoke("find", "heat", "--kind", "methods").stdout
    assert invoke("find", "heat", "--kind", "appendix").stdout == "No passage found.\n"
    assert "with this title" in invoke("find", "heat", "--paper", "x").stdout
    assert invoke("find", "heat", "--kind", "references").exit_code == 2


@pytest.mark.usefixtures("two_papers")
def test_deleting_texts_deletes_their_passages() -> None:
    invoke("find", "pumps")
    assert len(LancePassageStore(PASSAGES)) == 3
    runner.invoke(app, ["texts", "--route", "wiley_tdm", "--delete", "--yes"])
    assert len(LancePassageStore(PASSAGES)) == 1


def test_find_without_texts() -> None:
    assert invoke("find", "pumps").stdout == "No saved full texts.\n"
    with PaperRegistry(REGISTRY):
        pass
    assert invoke("find", "pumps").stdout == "No saved full texts.\n"
    assert not PASSAGES.exists()


@pytest.mark.usefixtures("two_papers")
def test_find_with_an_invalid_config() -> None:
    (STUB_CONFIG / "retrieval.yaml").write_text("unknown: 1")
    result = invoke("find", "pumps")
    assert result.exit_code == 2
    assert "invalid retrieval config" in result.stderr
