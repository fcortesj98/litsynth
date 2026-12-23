from collections.abc import Iterator
from datetime import date
from typing import Any

import pytest

from litsynth.core.errors import RegistryError
from litsynth.core.models import Document, Paper, PaperIds, ResearchBrief, Section
from litsynth.screening.models import ScreeningDecision
from litsynth.storage.memory import BriefMemory, brief_key
from litsynth.storage.registry import PaperRegistry

BRIEF = ResearchBrief(question="How is RAG used?", subject="RAG")


@pytest.fixture
def registry() -> Iterator[PaperRegistry]:
    with PaperRegistry() as reg:
        yield reg


def paper(title: str = "A Study", **ids: str) -> Paper:
    return Paper(title=title, ids=PaperIds.model_validate(ids), year=2024, abstract="Text.")


def decision(key: str, status: str = "no_pdf", **fields: Any) -> ScreeningDecision:
    return ScreeningDecision.model_validate(
        {"key": key, "relevance": 3, "reason": "Fits.", "status": status}
        | {"stage": "abstract", "decided_by": "model"}
        | fields
    )


def test_brief_key_changes_with_any_field() -> None:
    changed: list[dict[str, Any]] = [
        {"question": "Other?"},
        {"subject": None},
        {"domain": "maintenance"},
        {"inclusion": ("a",)},
        {"exclusion": ("a",)},
        {"since": date(2020, 1, 1)},
    ]
    keys = {brief_key(BRIEF.model_copy(update=change)) for change in changed}
    assert len(keys | {brief_key(BRIEF)}) == len(changed) + 1
    assert brief_key(BRIEF) == brief_key(BRIEF.model_copy())


def test_a_paper_that_gained_an_identifier_keeps_its_decision(registry: PaperRegistry) -> None:
    memory = BriefMemory(registry, BRIEF)
    preprint = paper(arxiv="2401.00001")
    memory.save([preprint], {preprint.key: decision(preprint.key)}, [preprint.key], {})
    published = paper(arxiv="2401.00001", doi="10.1000/a")
    known = memory.recall([published])
    assert known.decisions == {published.key: decision(published.key)}
    assert known.full_text_tried == known.earlier == {published.key}


def test_records_that_turn_out_to_be_one_paper_are_merged(registry: PaperRegistry) -> None:
    memory = BriefMemory(registry, BRIEF)
    both = paper(arxiv="2401.00001", doi="10.1000/a")
    memory.save([both], {both.key: decision(both.key)}, [], {})
    known = memory.recall([paper("Short title", arxiv="2401.00001"), paper(doi="10.1000/a")])
    assert [p.ids for p in known.papers] == [both.ids]
    assert list(known.decisions) == [both.key]


def test_a_full_text_decision_counts_as_tried(registry: PaperRegistry) -> None:
    memory = BriefMemory(registry, BRIEF)
    read = paper(doi="10.1000/a")
    memory.save([read], {read.key: decision(read.key, "accepted", stage="full")}, [], {})
    assert memory.recall([]).full_text_tried == {read.key}


def test_a_paper_without_a_decision_is_still_new(registry: PaperRegistry) -> None:
    memory = BriefMemory(registry, BRIEF)
    memory.save([paper(doi="10.1000/a")], {}, [], {})
    known = memory.recall([paper(doi="10.1000/a")])
    assert (known.decisions, known.earlier) == ({}, frozenset())


def test_an_unreadable_decision_is_ignored(registry: PaperRegistry) -> None:
    memory = BriefMemory(registry, BRIEF)
    found = paper(doi="10.1000/a")
    memory.save([found], {found.key: decision(found.key)}, [], {})
    registry._conn.execute("UPDATE decisions SET decision_json = '{}'")
    assert memory.recall([found]).decisions == {}


def test_read_errors_are_wrapped() -> None:
    registry = PaperRegistry()
    registry.close()
    with pytest.raises(RegistryError, match="cannot read"):
        BriefMemory(registry, BRIEF).recall([])


def test_queries_are_kept_per_agent_and_brief(registry: PaperRegistry) -> None:
    memory = BriefMemory(registry, BRIEF)
    assert memory.queries() == {}
    memory.save([], {}, [], {"scholarly": ("b", "a"), "web": ("w",)})
    memory.save([], {}, [], {"scholarly": ("c", "a")})
    assert memory.queries() == {"scholarly": ("b", "a", "c"), "web": ("w",)}
    other = BRIEF.model_copy(update={"domain": "aviation"})
    assert BriefMemory(registry, other).queries() == {}


def full_text(key: str, route: str = "arxiv") -> Document:
    section = Section(title="Results", kind="results", level=1, start=0, end=11)
    return Document(
        paper_key=key,
        status="full_text",
        text="Results: 42",
        route=route,
        sections=(section,),
        page_starts=(0,),
    )


def test_texts_are_shared_between_briefs(registry: PaperRegistry) -> None:
    known, other = paper(doi="10.5555/a"), paper("Another Work", doi="10.5555/b")
    memory = BriefMemory(registry, BRIEF)
    memory.save_texts([known, other], [full_text(known.key, "wiley_tdm")])

    # The same work, found later with one more identifier.
    again = paper(doi="10.5555/a", pmid="1")
    later = BriefMemory(registry, ResearchBrief(question="Something else?"))
    assert later.texts([again, other, paper("Never Seen")]) == {
        again.key: full_text(again.key, "wiley_tdm")
    }


def test_only_full_texts_are_saved(registry: PaperRegistry) -> None:
    known = paper(doi="10.5555/a")
    abstract = Document(paper_key=known.key, status="abstract_only", text="Text.", route="stub")
    BriefMemory(registry, BRIEF).save_texts([known], [abstract])
    assert registry.list_texts() == []
    assert not registry.seen(known)


def test_texts_and_decisions_belong_to_one_run(registry: PaperRegistry) -> None:
    known = paper(doi="10.5555/a")
    memory = BriefMemory(registry, BRIEF)
    memory.save_texts([known], [full_text(known.key)])
    memory.save([known], {known.key: decision(known.key, "accepted")}, [], {})
    assert registry._conn.execute("SELECT count(*) FROM runs").fetchone() == (1,)
