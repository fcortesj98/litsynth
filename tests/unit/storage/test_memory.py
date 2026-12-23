from collections.abc import Iterator
from datetime import date
from typing import Any

import pytest

from litsynth.core.errors import RegistryError
from litsynth.core.models import Paper, PaperIds, ResearchBrief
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
