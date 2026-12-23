"""The passage store, with a real LanceDB in a temporary folder."""

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from litsynth.core.errors import RetrievalError
from litsynth.retrieval.passages import Passage
from litsynth.storage.passages import LancePassageStore, PassageFilter, PassageRow

ANY = PassageFilter()


def row(
    paper_id: int,
    text: str,
    vector: Sequence[float] = (1.0, 0.0),
    *,
    start: int = 0,
    year: int | None = 2024,
    metadata: str = "A paper",
    **fields: Any,
) -> PassageRow:
    passage = Passage(text=text, start=start, end=start + len(text), **fields)
    return PassageRow(paper_id, f"v{paper_id}", year, metadata, passage, vector)


def ids(scored: list[tuple[str, float]]) -> list[str]:
    return [passage_id for passage_id, _ in scored]


@pytest.fixture
def store(tmp_path: Path) -> LancePassageStore:
    store = LancePassageStore(tmp_path / "passages", signature="s")
    store.add(
        [
            row(1, "The pump failed.", (1.0, 0.0), kind="results", page=3, section="Results > A"),
            row(1, "We measured pressures.", (0.8, 0.6), start=100, kind="methods"),
            row(2, "Sensors on a pump.", (0.0, 1.0), year=2019, metadata="Turbines, O'Neil"),
            row(3, "Nothing in common.", (-1.0, 0.0), year=None),
        ]
    )
    store.refresh()
    return store


def test_an_empty_store_finds_nothing(tmp_path: Path) -> None:
    store = LancePassageStore(tmp_path / "passages")
    store.add([])
    store.refresh()
    store.remove([1])
    assert (len(store), store.versions(), store.get(["1:0"])) == (0, {}, {})
    assert store.nearest([1.0, 0.0], 5, ANY) == []
    assert store.matching("pump", 5, ANY) == []


def test_searches_order_by_similarity(store: LancePassageStore) -> None:
    assert ids(store.nearest([1.0, 0.1], 3, ANY)) == ["1:0", "1:100", "2:0"]
    assert set(ids(store.matching("pumps", 5, ANY))) == {"1:0", "2:0"}
    assert ids(store.matching("measuring pressure", 5, ANY)) == ["1:100"]
    assert ids(store.matching("o'neil turbine", 5, ANY, column="metadata")) == ["2:0"]
    assert store.matching("  ", 5, ANY) == []


def test_filters(store: LancePassageStore) -> None:
    def nearest(only: PassageFilter) -> set[str]:
        return set(ids(store.nearest([1.0, 0.0], 9, only)))

    assert nearest(PassageFilter(since_year=2020)) == {"1:0", "1:100"}  # 3 has no year
    assert nearest(PassageFilter(kinds=["methods", "other"])) == {"1:100", "2:0", "3:0"}
    assert nearest(PassageFilter(paper_ids=[1, 2], kinds=["results"])) == {"1:0"}
    assert nearest(PassageFilter(paper_ids=[])) == set()
    assert ids(store.matching("pump", 9, PassageFilter(paper_ids=[2]))) == ["2:0"]
    assert ids(store.matching("pump", 9, ANY, among=["1:0", "3:0"])) == ["1:0"]
    assert store.matching("pump", 9, ANY, among=[]) == []


def test_a_passage_comes_back_whole(store: LancePassageStore) -> None:
    found = store.get(["1:0", "9:9"])
    assert found == {
        "1:0": (
            1,
            Passage(
                text="The pump failed.",
                start=0,
                end=16,
                section="Results > A",
                kind="results",
                page=3,
            ),
        )
    }


def test_rows_added_later_are_found(store: LancePassageStore) -> None:
    store.add([row(4, "A zebra pump.", (0.9, 0.1))])
    assert ids(store.matching("zebra", 5, ANY)) == ["4:0"]
    store.refresh()
    assert ids(store.matching("zebra", 5, ANY)) == ["4:0"]
    assert store.versions() == {1: "v1", 2: "v2", 3: "v3", 4: "v4"}


def test_removed_passages_leave_no_old_files(store: LancePassageStore, tmp_path: Path) -> None:
    before = {p for p in tmp_path.rglob("*.lance") if p.is_file()}
    assert before
    store.remove([1, 9])
    # LanceDB would keep the rows in its older files, so no older file may be left.
    assert not before & {p for p in tmp_path.rglob("*.lance") if p.is_file()}
    assert store.versions() == {2: "v2", 3: "v3"}
    assert ids(store.matching("pump", 5, ANY)) == ["2:0"]

    left = set(tmp_path.rglob("*.lance"))
    store.remove([9])  # nothing to remove, nothing rewritten
    assert set(tmp_path.rglob("*.lance")) == left
    store.remove([2, 3])
    assert (len(store), store.nearest([1.0, 0.0], 5, ANY)) == (0, [])
    store.add([row(5, "A new start.")])
    assert store.versions() == {5: "v5"}


def test_a_folder_is_reopened_or_emptied_by_signature(
    store: LancePassageStore, tmp_path: Path
) -> None:
    path = tmp_path / "passages"
    assert len(LancePassageStore(path, signature="s")) == 4
    assert len(LancePassageStore(path)) == 4
    assert len(LancePassageStore(path, signature="another model")) == 0
    assert len(LancePassageStore(path, signature="another model")) == 0
    (path / "signature.json").write_text("{")
    assert len(LancePassageStore(path, signature="another model")) == 0


def test_an_hnsw_index_finds_the_same(tmp_path: Path) -> None:
    numbers = random.Random(1)  # noqa: S311 - not a secret

    def vector() -> list[float]:
        values = [numbers.gauss(0, 1) for _ in range(16)]
        length = sum(v * v for v in values) ** 0.5
        return [v / length for v in values]

    rows = [row(i, f"Passage {i}.", vector()) for i in range(400)]
    exact = LancePassageStore(tmp_path / "exact")
    fast = LancePassageStore(tmp_path / "fast", hnsw_above=400)
    for store in (exact, fast):
        store.add(rows[:399])
        store.refresh()
        store.add(rows[399:])
        store.refresh()
    assert fast._table is not None
    assert "vector" in {c for i in fast._table.list_indices() for c in i.columns}
    queries = [vector() for _ in range(20)]
    same = sum(
        len(set(ids(exact.nearest(q, 10, ANY))) & set(ids(fast.nearest(q, 10, ANY))))
        for q in queries
    )
    assert same >= 0.95 * 200


def test_errors_are_wrapped(store: LancePassageStore) -> None:
    with pytest.raises(RetrievalError, match="cannot search the passage index"):
        store.nearest([1.0, 0.0, 0.0], 5, ANY)  # another dimension
