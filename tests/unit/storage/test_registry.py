import sqlite3
import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from litsynth.core.errors import RegistryError
from litsynth.core.models import Author, Paper, PaperIds, ParsedText, Section
from litsynth.storage.registry import (
    _MIGRATIONS,
    SCHEMA_VERSION,
    PaperRegistry,
    StoredText,
)


def paper(title: str = "A Study", *, author: str = "Ada Lovelace", **fields: Any) -> Paper:
    ids = PaperIds.model_validate(fields.pop("ids", {}))
    return Paper(title=title, ids=ids, authors=(Author(name=author),), **fields)


class FakeClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.now += timedelta(minutes=1)
        return self.now


@pytest.fixture
def registry() -> Iterator[PaperRegistry]:
    with PaperRegistry(clock=FakeClock()) as reg:
        yield reg


def test_new_on_first_record_and_seen_after(registry: PaperRegistry) -> None:
    run = registry.start_run("q")
    p = paper(ids={"doi": "10.1000/a"})
    assert not registry.seen(p)

    [first] = registry.record([p], run)
    assert first.is_new
    assert registry.seen(p)

    [second] = registry.record([p], registry.start_run("q"))
    assert not second.is_new
    assert second.paper_id == first.paper_id


def test_identifier_gained_later_keeps_paper_id(registry: PaperRegistry) -> None:
    [preprint] = registry.record(
        [paper(ids={"arxiv": "2401.01234"}, venue="arXiv", year=2024)], registry.start_run("q1")
    )
    published = paper(
        ids={"arxiv": "2401.01234", "doi": "10.1000/pub"}, venue="Journal", is_peer_reviewed=True
    )
    [again] = registry.record([published], registry.start_run("q2"))

    assert again.paper_id == preprint.paper_id
    assert not again.is_new
    assert registry.find(PaperIds(doi="10.1000/pub")) == preprint.paper_id
    stored = registry.get(preprint.paper_id)
    assert stored is not None
    assert stored.venue == "Journal"
    assert stored.year == 2024


def test_published_version_matches_stored_preprint_by_title(registry: PaperRegistry) -> None:
    [preprint] = registry.record(
        [paper(ids={"arxiv": "2401.01234"}, year=2024)], registry.start_run("q1")
    )
    published = paper("A study.", ids={"doi": "10.1000/pub"}, year=2025)
    assert registry.seen(published)
    [again] = registry.record([published], registry.start_run("q2"))
    assert again.paper_id == preprint.paper_id
    assert again.paper.ids == PaperIds(arxiv="2401.01234", doi="10.1000/pub")


def test_same_title_with_conflicting_doi_is_a_new_paper(registry: PaperRegistry) -> None:
    run = registry.start_run("q")
    first, second = registry.record(
        [paper(ids={"doi": "10.1000/a"}), paper(ids={"doi": "10.1000/b"})], run
    )
    assert first.is_new
    assert second.is_new
    assert first.paper_id != second.paper_id


def test_papers_without_identifiers_match_by_title(registry: PaperRegistry) -> None:
    registry.record([paper(year=2020)], registry.start_run("q1"))
    assert registry.seen(paper("a STUDY", year=2020))
    assert not registry.seen(paper("A Study", year=2023))
    assert not registry.seen(paper("???"))


def test_new_in_run_lists_only_first_seen_papers(registry: PaperRegistry) -> None:
    run1 = registry.start_run("q1")
    registry.record([paper("Old", ids={"pmid": "1"})], run1)
    run2 = registry.start_run("q2")
    registry.record([paper("Old", ids={"pmid": "1"}), paper("New", ids={"pmid": "2"})], run2)

    assert [p.title for p in registry.new_in_run(run1)] == ["Old"]
    assert [p.title for p in registry.new_in_run(run2)] == ["New"]
    assert registry.new_in_run("no-such-run") == []


def test_identifier_owned_by_another_entry_stays_there(registry: PaperRegistry) -> None:
    run = registry.start_run("q")
    a, b = registry.record(
        [paper("First", ids={"doi": "10.1000/a"}), paper("Second", ids={"pmid": "5"})], run
    )
    # A record bridging both entries attaches to the first match; pmid 5 stays with entry b.
    [bridge] = registry.record([paper("First", ids={"doi": "10.1000/a", "pmid": "5"})], run)
    assert bridge.paper_id == a.paper_id
    assert registry.find(PaperIds(pmid="5")) == b.paper_id


def test_get_unknown_paper_returns_none(registry: PaperRegistry) -> None:
    assert registry.get(12345) is None
    assert registry.find(PaperIds(doi="10.1000/none")) is None


def test_record_rejects_unknown_run(registry: PaperRegistry) -> None:
    with pytest.raises(RegistryError, match="unknown run_id"):
        registry.record([paper()], "missing")


def test_failure_rolls_back_whole_record_call(registry: PaperRegistry) -> None:
    run = registry.start_run("q")
    good = paper(ids={"doi": "10.1000/a"})
    with pytest.raises(AttributeError):
        registry.record([good, object()], run)  # type: ignore[list-item]
    assert not registry.seen(good)
    assert registry.new_in_run(run) == []


def test_sqlite_errors_are_wrapped(registry: PaperRegistry) -> None:
    with pytest.raises(RegistryError, match="operation failed"), registry._transaction():
        registry._conn.execute("INSERT INTO no_such_table VALUES (1)")


def test_file_database_persists_and_is_versioned(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "registry.sqlite3"
    p = paper(ids={"doi": "10.1000/a"})
    with PaperRegistry(path) as reg:
        assert reg.schema_version == SCHEMA_VERSION
        reg.record([p], reg.start_run("q"))
    with PaperRegistry(path) as reg:
        assert reg.schema_version == SCHEMA_VERSION
        assert reg.seen(p)


def test_a_first_version_file_is_upgraded(tmp_path: Path) -> None:
    path = tmp_path / "registry.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.executescript(f"{_MIGRATIONS[0]} PRAGMA user_version = 1;")
        conn.execute("INSERT INTO runs VALUES ('r', '2026-01-01', 'q')")
        conn.execute(
            "INSERT INTO papers VALUES (1, ?, 'a study', '2026-01-01', '2026-01-01', 'r')",
            (paper().model_dump_json(),),
        )
    conn.close()
    with PaperRegistry(path) as reg:
        assert reg.schema_version == SCHEMA_VERSION
        assert reg.seen(paper())
        assert reg.decisions("any") == {}
        assert reg.list_texts() == []


def test_newer_schema_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "registry.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    conn.close()
    with pytest.raises(RegistryError, match="newer"):
        PaperRegistry(path)


def test_unopenable_path_raises_registry_error(tmp_path: Path) -> None:
    with pytest.raises(RegistryError, match="cannot open"):
        PaperRegistry(tmp_path)  # a directory, not a database file


def test_non_database_file_raises_registry_error(tmp_path: Path) -> None:
    path = tmp_path / "registry.sqlite3"
    path.write_bytes(b"this is not a sqlite database, just some text" * 50)
    with pytest.raises(RegistryError, match="cannot open"):
        PaperRegistry(path)


def test_registry_can_be_used_from_other_threads(registry: PaperRegistry) -> None:
    run = registry.start_run("q")
    errors: list[BaseException] = []

    def worker(n: int) -> None:
        try:
            registry.record([paper(f"Paper {n}", ids={"pmid": str(n + 1)})], run)
        except BaseException as error:  # pragma: no cover - only on failure
            errors.append(error)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert len(registry.new_in_run(run)) == 5


# --- full texts -----------------------------------------------------------------------------


def stored(route: str, body: str = "We did it.") -> StoredText:
    text = f"Methods\n\n{body}"
    section = Section(title="Methods", kind="methods", level=1, start=0, end=len(text))
    return StoredText(ParsedText(text=text, sections=(section,), page_starts=(0,)), route)


def save(registry: PaperRegistry, **routes: str) -> list[int]:
    """One paper per keyword, titled by it, with a text from the given route."""
    papers = [paper(title) for title in routes]
    ids = [r.paper_id for r in registry.record(papers, registry.start_run("q"))]
    registry.save_texts({i: stored(route) for i, route in zip(ids, routes.values(), strict=True)})
    return ids


def test_a_text_comes_back_with_its_sections_and_pages(registry: PaperRegistry) -> None:
    [paper_id] = save(registry, one="arxiv")
    assert registry.texts([paper_id, 99]) == {paper_id: stored("arxiv")}
    registry.save_texts({paper_id: stored("europe_pmc", "Better.")})
    assert registry.texts([paper_id]) == {paper_id: stored("europe_pmc", "Better.")}


def test_texts_are_listed_and_deleted_by_route(registry: PaperRegistry) -> None:
    ids = save(registry, b="wiley_tdm", a="wiley_tdm", c="arxiv")
    listed = registry.list_texts()
    assert [(info.route, info.title) for info in listed] == [
        ("arxiv", "c"),
        ("wiley_tdm", "a"),
        ("wiley_tdm", "b"),
    ]
    assert listed[0].characters == len(stored("arxiv").parsed.text)
    assert listed[0].saved_at.year == 2026

    assert registry.delete_texts("wiley_tdm") == 2
    assert list(registry.texts(ids)) == [ids[2]]
    assert registry.get(ids[0]) is not None  # the paper itself stays
    assert registry.delete_texts() == 1
    assert registry.list_texts() == []


def test_a_deleted_text_leaves_the_files(tmp_path: Path) -> None:
    path = tmp_path / "registry.sqlite3"
    marker = "unmistakable sentence. " * 500 + "End."
    with PaperRegistry(path) as reg:
        [paper_id] = save(reg, one="elsevier_tdm")
        reg.save_texts({paper_id: stored("elsevier_tdm", marker)})

        def on_disk() -> bool:
            return any(b"unmistakable" in p.read_bytes() for p in tmp_path.iterdir())

        assert on_disk()
        reg.delete_texts("elsevier_tdm")
        assert not on_disk()


def test_an_unreadable_text_is_left_out(registry: PaperRegistry) -> None:
    good, bad, broken = save(registry, a="arxiv", b="arxiv", c="arxiv")
    registry._conn.execute(
        "UPDATE texts SET layout_json = '{\"page_starts\": [999]}' WHERE paper_id = ?", (bad,)
    )
    registry._conn.execute("UPDATE texts SET layout_json = '{' WHERE paper_id = ?", (broken,))
    assert list(registry.texts([good, bad, broken])) == [good]
