"""Golden sets, the scores and the collector, with made-up papers and fake sources."""

import runpy
from collections.abc import Collection, Sequence
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, ClassVar

import pytest

from litsynth.agents.base import AgentDeps
from litsynth.agents.pipeline import ScreeningSettings
from litsynth.agents.stages import ScreenInput, ScreenOutput
from litsynth.agents.stubs import StubScreen
from litsynth.core.errors import BudgetExceededError, GoldenSetError, SourceError
from litsynth.core.models import Paper, PaperIds, ResearchBrief
from litsynth.core.settings import Settings
from litsynth.evals import collect as collect_module
from litsynth.evals.collect import collect, free_sources, main, sample
from litsynth.evals.golden import GoldenSet, LabelledPaper, load_golden_set, save_unlabelled
from litsynth.evals.screening import ScreeningScores, report, score, screen_abstracts
from litsynth.sources.base import SourceQuery
from litsynth.testing.sources import FakeSourcePool, raising, returning

CONFIG = Path(__file__).parents[3] / "config"
BRIEF = ResearchBrief(question="Which twin?", subject="digital twin", since=date(2021, 1, 1))


def paper(n: int, **changes: Any) -> Paper:
    values = {
        "ids": PaperIds(doi=f"10.5555/g.{n}"),
        "title": f"Made-up paper {n} é",
        "year": 2024,
        "abstract": f"Abstract: number {n}.",
        "sources": ("a",),
    }
    return Paper(**(values | changes))


def golden(*labels: bool | None) -> GoldenSet:
    entries = tuple(LabelledPaper(relevant=v, paper=paper(i)) for i, v in enumerate(labels))
    return GoldenSet(name="set", brief=BRIEF, papers=entries)


class ScriptedScreen(StubScreen):
    """Scores paper ``n`` with ``scores[n]``."""

    scores = (5, 2, 1, 4, 2, 0)

    async def run(self, data: ScreenInput) -> ScreenOutput:
        output = await super().run(data)
        return ScreenOutput(
            judgements=tuple(
                j.model_copy(update={"relevance": self.scores[int(j.key.rsplit(".", 1)[1])]})
                for j in output.judgements
            )
        )


class BrokeScreen(StubScreen):
    async def run(self, data: ScreenInput) -> ScreenOutput:
        raise BudgetExceededError(Decimal(1), Decimal(1), "llm_screen")


SETTINGS = Settings(_env_file=None)
DEPS = AgentDeps(settings=SETTINGS)


# --- files ----------------------------------------------------------------------------------


def test_save_label_and_load(tmp_path: Path) -> None:
    folder = tmp_path / "topic"
    save_unlabelled(folder, BRIEF, [paper(0), paper(1)])
    loaded = load_golden_set(folder)
    assert (loaded.name, loaded.brief) == ("topic", BRIEF)
    assert [e.paper for e in loaded.papers] == [paper(0), paper(1)]
    with pytest.raises(GoldenSetError, match="2 of 2 papers have no label"):
        _ = loaded.labels

    path = folder / "papers.yaml"
    text = path.read_text(encoding="utf-8")
    assert "paper 0 é" in text
    text = text.replace("- relevant:\n", "- relevant: yes\n", 1)
    path.write_text(text.replace("- relevant:\n", "- relevant: no\n", 1), encoding="utf-8")
    assert load_golden_set(folder).labels == {"doi:10.5555/g.0": True, "doi:10.5555/g.1": False}
    with pytest.raises(GoldenSetError, match="already exists"):
        save_unlabelled(folder, BRIEF, [paper(2)])


def test_invalid_sets(tmp_path: Path) -> None:
    save_unlabelled(tmp_path / "twice", BRIEF, [paper(0), paper(0)])
    with pytest.raises(GoldenSetError, match="more than once"):
        load_golden_set(tmp_path / "twice")
    save_unlabelled(tmp_path / "empty", BRIEF, [])
    with pytest.raises(GoldenSetError, match="0 of 0 papers"):
        _ = load_golden_set(tmp_path / "empty").labels


# --- scores ---------------------------------------------------------------------------------


async def test_scores_and_report() -> None:
    labelled = golden(True, True, True, False, False, False)
    decisions = await screen_abstracts(labelled, ScriptedScreen(DEPS), ScreeningSettings())
    scores = score(labelled.labels, decisions)
    assert set(scores.model_dump().values()) == {1}
    assert (scores.precision, scores.recall) == (1 / 2, 1 / 3)
    assert scores.recall_with_review == 2 / 3

    text = report(labelled, decisions)
    assert "6 papers, 3 relevant" in text
    assert "Precision 50% | recall 33%" in text
    assert "label yes, got rejected (score 1): Made-up paper 2" in text
    assert "label no, got shortlisted (score 4): Made-up paper 3" in text
    assert "Made-up paper 0" not in text  # agreements are not listed


async def test_undefined_ratios_are_not_zero() -> None:
    assert ScreeningScores().precision is None
    labelled = golden(False)
    decisions = await screen_abstracts(labelled, ScriptedScreen(DEPS), ScreeningSettings())
    assert "recall n/a" in report(labelled, decisions)


async def test_a_budget_stop_fails_the_eval() -> None:
    with pytest.raises(GoldenSetError, match="stopped early"):
        await screen_abstracts(golden(True), BrokeScreen(DEPS), ScreeningSettings())


# --- collecting -----------------------------------------------------------------------------


class FakeLookup:
    """Finds an abstract for paper 1 only."""

    name = "by_doi"
    batch_size = 10

    async def find(self, dois: Sequence[str]) -> dict[str, str]:
        return {doi: "Looked up." for doi in dois if doi == "10.5555/g.1"}


class CollectorPool(FakeSourcePool):
    lookups: ClassVar = {"by_doi": FakeLookup()}
    skipped_lookups: ClassVar = {"other": "no key"}

    def lookup_timeout(self, name: str) -> float:
        return 1.0


def test_sample_is_repeatable() -> None:
    papers = [paper(n) for n in range(10)]
    first = sample(papers, 5, seed=1)
    assert first == sample([*reversed(papers)], 5, seed=1)
    assert len(first) == 5
    assert len(sample(papers, 50, seed=1)) == 10


async def test_collect_searches_each_query_in_full_and_keeps_judgeable_papers() -> None:
    async def flaky(query: SourceQuery) -> list[Paper]:
        if query.text == "near miss":
            raise SourceError("b", "HTTP 429")
        return [paper(3)]

    found = (paper(0), paper(1, abstract=None), paper(2, abstract=None), paper(4, year=2010))
    pool = CollectorPool({"a": returning(*found), "b": flaky, "c": returning()})
    result = await collect(
        BRIEF, pool.factory(), SETTINGS, ["near miss", "Near  miss"], per_query=50, count=9, seed=0
    )
    assert [(q.text, q.limit) for q in pool.sources["a"].queries] == [
        ("digital twin", 50),
        ("near miss", 50),
    ]
    # Paper 1's abstract was looked up; paper 2 has none; paper 4 is older than the brief allows.
    assert {p.title: p.abstract for p in result.papers} == {
        paper(0).title: paper(0).abstract,
        paper(1).title: "Looked up.",
        paper(3).title: paper(3).abstract,
    }
    assert result.candidates == 3
    assert result.failures == ("b: HTTP 429 [query: near miss]",)
    assert result.notes == (
        "c: no results [query: digital twin]",
        "c: no results [query: near miss]",
        "other: skipped, no key",
    )


def test_paid_sources_are_left_out() -> None:
    names = set(free_sources(CONFIG / "sources.yaml").enabled)
    assert "arxiv" in names
    assert "google_scholar" not in names


@pytest.mark.parametrize("fails", [True, False])
def test_main(
    fails: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    other = raising(RuntimeError("x")) if fails else returning()
    pool = CollectorPool({"a": returning(paper(0), paper(1)), "b": other})

    def open_pool(config: Any, *, kinds: Collection[Any]) -> Any:
        return pool.factory()(kinds)

    monkeypatch.setattr(collect_module, "McpSourcePool", open_pool)
    monkeypatch.setattr(collect_module, "load_settings", lambda: SETTINGS)
    args = ["--brief", str(CONFIG / "brief.example.yaml"), "--out", str(tmp_path / "s")]
    args += ["--sources", str(CONFIG / "sources.yaml"), "--count", "1"]
    assert main(args) == 0
    printed = capsys.readouterr()
    assert "1 papers to label" in printed.out
    assert "drawn at random from 2" in printed.out
    assert ("WARNING: some searches failed" in printed.err) is fails
    assert len(load_golden_set(tmp_path / "s").papers) == 1

    assert main(args) == 2
    assert "already exists" in capsys.readouterr().err


def test_module_runs_main(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["collect", "--help"])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(collect_module.__file__), run_name="__main__")
    assert stopped.value.code == 0
