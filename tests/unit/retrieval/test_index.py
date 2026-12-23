"""Indexing and fused search, with a real LanceDB and a stand-in for the model."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from litsynth.core.models import Author, Paper, PaperIds
from litsynth.parsing import parse_text
from litsynth.retrieval.config import RetrievalConfig
from litsynth.retrieval.index import PassageIndex, signature
from litsynth.storage.passages import LancePassageStore, PassageFilter
from litsynth.storage.registry import PaperRegistry, StoredText
from litsynth.testing.embedder import FakeEmbedder

PUMPS = "## Introduction\n\nPumps wear out.\n\n## Results\n\nVibration reveals a broken bearing."
OVENS = "## Results\n\nThe oven temperature rises.\n\n## References\n\n[1] Pumps. A list."


@pytest.fixture
def registry() -> Iterator[PaperRegistry]:
    with PaperRegistry() as registry:
        yield registry


def save(registry: PaperRegistry, title: str, text: str, **fields: object) -> int:
    paper = Paper.model_validate({"title": title, "ids": PaperIds(), "year": 2024} | fields)
    [result] = registry.record([paper], registry.start_run("q"))
    registry.save_texts({result.paper_id: StoredText(parse_text(text), "arxiv")})
    return result.paper_id


def make(
    registry: PaperRegistry,
    path: Path,
    embedder: FakeEmbedder | None = None,
    **search: object,
) -> PassageIndex:
    embedder = embedder or FakeEmbedder({"heat": "temperature"})
    config = RetrievalConfig.model_validate({"search": search})
    store = LancePassageStore(path, signature=signature(config, embedder))
    return PassageIndex(registry, store, embedder, config)


def test_a_text_is_indexed_once(registry: PaperRegistry, tmp_path: Path) -> None:
    save(registry, "On pumps", PUMPS)
    embedder = FakeEmbedder()
    told: list[tuple[int, int, str]] = []
    index = make(registry, tmp_path / "p", embedder)
    assert index.sync(lambda *step: told.append(step)) == 1
    assert told == [(1, 1, "On pumps")]
    assert embedder.embedded == [
        "On pumps\nIntroduction\nPumps wear out.",
        "On pumps\nResults\nVibration reveals a broken bearing.",
    ]
    assert index.sync() == 0
    assert make(registry, tmp_path / "p", embedder).sync() == 0
    assert len(embedder.embedded) == 2


def test_changes_of_the_registry_reach_the_index(registry: PaperRegistry, tmp_path: Path) -> None:
    pumps, ovens = save(registry, "On pumps", PUMPS), save(registry, "On ovens", OVENS)
    index = make(registry, tmp_path / "p")
    assert index.sync() == 2
    # A better text, and metadata that was not known before.
    save(registry, "On pumps", PUMPS.replace("bearing", "seal"), venue="Journal of Pumps")
    assert index.sync() == 1
    assert [h.paper_id for h in index.search("seal", limit=1)] == [pumps]
    registry.delete_texts()
    save(registry, "On ovens", OVENS)
    assert index.sync() == 1
    assert {h.paper_id for h in index.search("seal vibration oven")} == {ovens}


def test_another_model_rebuilds_the_index(registry: PaperRegistry, tmp_path: Path) -> None:
    save(registry, "On pumps", PUMPS)
    assert make(registry, tmp_path / "p").sync() == 1
    assert make(registry, tmp_path / "p", FakeEmbedder(name="other")).sync() == 1


def test_a_hit_says_where_and_why(registry: PaperRegistry, tmp_path: Path) -> None:
    save(registry, "On pumps", PUMPS)
    ovens = save(registry, "On ovens", OVENS, authors=(Author(name="Ada Lovelace"),))
    index = make(registry, tmp_path / "p")
    index.sync()
    best = index.search("oven heat Lovelace")[0]
    assert (best.paper_id, best.paper.title) == (ovens, "On ovens")
    assert best.passage.section == "Results"
    assert best.places == {"meaning": 1, "keywords": 1, "metadata": 1}
    # "heat" is not in the text: only the meaning finds it.
    alone = index.search("heat")[0]
    assert (alone.paper_id, "keywords" in alone.places) == (ovens, False)


def test_references_are_not_found(registry: PaperRegistry, tmp_path: Path) -> None:
    save(registry, "On ovens", OVENS)
    index = make(registry, tmp_path / "p", weights={"keywords": 1})
    index.sync()
    assert index.search("pumps list") == []


def test_rankings_can_be_turned_off(registry: PaperRegistry, tmp_path: Path) -> None:
    save(registry, "On pumps", PUMPS)
    index = make(registry, tmp_path / "p", weights={"meaning": 1, "keywords": 0})
    index.sync()
    assert [set(h.places) for h in index.search("pumps")] == [{"meaning"}] * 2


def test_filters_and_limit(registry: PaperRegistry, tmp_path: Path) -> None:
    save(registry, "On pumps", PUMPS, year=2019)
    ovens = save(registry, "On ovens", OVENS)
    index = make(registry, tmp_path / "p")
    index.sync()
    assert len(index.search("results of pumps", limit=2)) == 2
    recent = index.search("pumps", only=PassageFilter(since_year=2020))
    assert {h.paper_id for h in recent} == {ovens}


def test_a_paper_missing_from_the_registry_is_skipped(
    registry: PaperRegistry, tmp_path: Path
) -> None:
    save(registry, "On pumps", PUMPS)
    make(registry, tmp_path / "p").sync()
    with PaperRegistry() as empty:
        assert make(empty, tmp_path / "p").search("pumps") == []


def test_an_unreadable_text_is_left_out(registry: PaperRegistry, tmp_path: Path) -> None:
    paper_id = save(registry, "On pumps", PUMPS)
    registry._conn.execute("UPDATE texts SET layout_json = '{' WHERE paper_id = ?", (paper_id,))
    index = make(registry, tmp_path / "p")
    index.sync()
    assert index.search("pumps") == []
