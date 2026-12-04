from datetime import date
from typing import Any

import pytest

from litsynth.core.errors import ScreeningCoverageError
from litsynth.core.models import Paper, PaperIds, ResearchBrief
from litsynth.screening.models import Conditions, ScreeningJudgement
from litsynth.screening.rules import (
    SUBSTANTIAL_ABSTRACT_WORDS,
    check_coverage,
    effective_type,
    finalize,
    judge,
    normalize_title,
    prefilter,
    tier_for,
)

BRIEF = ResearchBrief(question="RAG for industrial maintenance?", since=date(2020, 1, 1))
YES = dict.fromkeys(
    ("central_subject", "research_document", "verifiable_contribution", "domain_match"), "yes"
)


def paper(**overrides: Any) -> Paper:
    data: dict[str, Any] = {
        "ids": PaperIds(doi="10.5555/a"),
        "title": "Retrieval-augmented generation for maintenance logs",
        "year": 2023,
        "abstract": "We study retrieval-augmented generation on maintenance logs. " * 8,
    }
    return Paper(**(data | overrides))


def judgement(relevance: int, **overrides: Any) -> ScreeningJudgement:
    data: dict[str, Any] = {
        "key": paper().key,
        "type": "paper",
        "subjects": ["rag"],
        "relevance": relevance,
        "conditions": Conditions.model_validate(YES),
        "reason": "Relevant.",
    }
    return ScreeningJudgement.model_validate(data | overrides)


# --- prefilter ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"year": 2019}, "outside the period"),
        ({"is_retracted": True}, "retracted"),
        ({"publication_type": "Erratum"}, "Publication type 'erratum'"),
        ({"publication_type": "expression-of-concern"}, "not a research contribution"),
        ({"title": "Erratum: RAG for maintenance"}, "Title marks an erratum"),
        ({"title": "Corrigendum to 'RAG'"}, "Title marks an erratum"),
        ({"title": "Retraction notice"}, "Title marks an erratum"),
        ({"title": "Notice of Retraction: RAG"}, "Title marks an erratum"),
        ({"title": "Editorial: a new era"}, "Title marks an erratum"),
        ({"title": "Expression of Concern: RAG"}, "Title marks an erratum"),
        ({"title": "[Erratum] RAG for maintenance"}, "Title marks an erratum"),
        ({"title": "<i>Correction</i>: RAG"}, "Title marks an erratum"),
        ({"title": "\u201cErratum\u201d \u2013 RAG"}, "Title marks an erratum"),
        ({"title": "Rectificatif : RAG"}, "Title marks an erratum"),
        ({"title": "Correcci\u00f3n de: RAG"}, "Title marks an erratum"),
        ({"title": "Erratum", "abstract": "Too short to count."}, "Title marks an erratum"),
    ],
)
def test_prefilter_rejects(overrides: dict[str, Any], reason: str) -> None:
    decision = prefilter(paper(**({"abstract": None} | overrides)), BRIEF)
    assert decision is not None
    assert (decision.status, decision.relevance, decision.decided_by) == ("rejected", 0, "rules")
    assert reason in decision.reason


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"year": 2020},  # same year as `since`: cannot be ruled out from the year alone
        {"year": None},  # unknown year goes to the model, capped later
        {"title": "Editorials in science: a corpus study"},
        {"title": "Correctional facilities and RAG"},
        {"title": "Editorial board effects on citation rates"},
        {"title": "Retraction of glaciers measured by RAG"},  # a real paper with an abstract
        {"title": "Erratum detection in OCR text with RAG"},
        {"publication_type": "journal-article"},
    ],
)
def test_prefilter_passes(overrides: dict[str, Any]) -> None:
    assert prefilter(paper(**overrides), BRIEF) is None


def test_title_rule_can_be_turned_off() -> None:
    erratum = paper(title="Erratum: RAG", abstract=None)
    assert prefilter(erratum, BRIEF) is not None
    assert prefilter(erratum, BRIEF, title_rule=False) is None


def test_title_rule_needs_a_short_or_missing_abstract() -> None:
    with_abstract = paper(title="Erratum: RAG", abstract="word " * SUBSTANTIAL_ABSTRACT_WORDS)
    assert prefilter(with_abstract, BRIEF) is None


@pytest.mark.parametrize(
    ("title", "normalized"),
    [
        ("  [Erratum]   RAG ", "Erratum] RAG"),
        ("<b>Editorial</b>: x", "Editorial : x"),
        ("\u201cQuoted\u201d", "Quoted\u201d"),
    ],
)
def test_normalize_title(title: str, normalized: str) -> None:
    assert normalize_title(title) == normalized


def test_prefilter_without_period_keeps_old_papers() -> None:
    assert prefilter(paper(year=1990), ResearchBrief(question="q")) is None


# --- judge ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("relevance", "status", "tier"),
    [
        (0, "rejected", None),
        (1, "rejected", None),
        (2, "ambiguous", None),
        (3, "shortlisted", "marginal"),
        (4, "shortlisted", "full"),
        (5, "shortlisted", "full"),
    ],
)
def test_score_bands(relevance: int, status: str, tier: str | None) -> None:
    decision = judge(judgement(relevance), paper(), BRIEF, stage="abstract")
    assert (decision.status, decision.tier, decision.overrides) == (status, tier, ())
    assert (decision.decided_by, decision.stage) == ("model", "abstract")
    assert decision.subjects == ("rag",)


@pytest.mark.parametrize("relevance", [2, 3, 5])
def test_failed_condition_rejects(relevance: int) -> None:
    conditions = Conditions.model_validate(YES | {"domain_match": "no"})
    decision = judge(judgement(relevance, conditions=conditions), paper(), BRIEF, stage="full")
    assert decision.status == "rejected"
    assert decision.tier is None
    assert decision.overrides == ("condition not met: domain_match",)


def test_failed_condition_on_low_score_needs_no_override() -> None:
    conditions = Conditions.model_validate(YES | {"domain_match": "no"})
    decision = judge(judgement(1, conditions=conditions), paper(), BRIEF, stage="abstract")
    assert (decision.status, decision.overrides) == ("rejected", ())


def test_unclear_centrality_caps_at_ambiguous() -> None:
    conditions = Conditions.model_validate(YES | {"central_subject": "unclear"})
    decision = judge(judgement(5, conditions=conditions), paper(), BRIEF, stage="abstract")
    assert decision.status == "ambiguous"
    assert decision.overrides == ("centrality of the subject is unclear",)


def test_unknown_year_caps_at_ambiguous_when_period_is_set() -> None:
    undated = paper(year=None)
    decision = judge(judgement(4, key=undated.key), undated, BRIEF, stage="abstract")
    assert decision.status == "ambiguous"
    assert "period cannot be checked" in decision.overrides[0]
    no_period = judge(
        judgement(4, key=undated.key), undated, ResearchBrief(question="q"), stage="abstract"
    )
    assert no_period.status == "shortlisted"


def test_cleanup_notes_are_kept_on_the_decision() -> None:
    cleaned = judgement(4, subjects=["rag", "study"])
    decision = judge(cleaned, paper(), BRIEF, stage="abstract")
    assert decision.notes == ("dropped generic subjects: study",)
    assert decision.overrides == ()


@pytest.mark.parametrize(
    ("brief", "subjects", "note"),
    [
        (
            ResearchBrief(question="q", subject="RAG", domain="Maintenance"),
            ("rag", "maintenance"),
            "used the brief's subject",
        ),
        (ResearchBrief(question="q"), (), "no specific subject returned"),
    ],
)
def test_subject_fallback(brief: ResearchBrief, subjects: tuple[str, ...], note: str) -> None:
    decision = judge(judgement(4, subjects=["study"]), paper(), brief, stage="abstract")
    assert decision.subjects == subjects
    assert decision.notes[-1].endswith(note)


def test_judgement_must_match_the_paper() -> None:
    with pytest.raises(ValueError, match="applied to paper"):
        judge(judgement(3, key="doi:10.5555/other"), paper(), BRIEF, stage="abstract")


# --- type and confidence ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "judged", "expected"),
    [
        ({}, "blog", "blog"),
        ({"is_peer_reviewed": True}, "preprint", "paper"),
        ({"ids": PaperIds(arxiv="2401.00001")}, "paper", "preprint"),
        ({"ids": PaperIds(arxiv="2401.00001"), "venue": "NeurIPS"}, "paper", "paper"),
        ({"ids": PaperIds(arxiv="2401.00001", doi="10.5555/a")}, "thesis", "thesis"),
    ],
)
def test_effective_type(overrides: dict[str, Any], judged: str, expected: str) -> None:
    assert effective_type(paper(**overrides), judged) == expected  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("judged", "confidence"),
    [("paper", "high"), ("preprint", "medium"), ("thesis", "medium"), ("blog", "low")],
)
def test_confidence_follows_type(judged: str, confidence: str) -> None:
    decision = judge(judgement(4, type=judged), paper(), BRIEF, stage="abstract")
    assert (decision.judged_type, decision.type, decision.confidence) == (
        judged,
        judged,
        confidence,
    )


def test_metadata_type_wins_and_model_type_is_kept() -> None:
    reviewed = paper(is_peer_reviewed=True)
    decision = judge(judgement(4, type="blog"), reviewed, BRIEF, stage="abstract")
    assert (decision.judged_type, decision.type, decision.confidence) == ("blog", "paper", "high")


def test_tier_for() -> None:
    assert [tier_for(r) for r in range(6)] == [None, None, None, "marginal", "full", "full"]


# --- finalize -------------------------------------------------------------------------------


def test_finalize_settles_shortlisted_papers() -> None:
    shortlisted = judge(judgement(4), paper(), BRIEF, stage="full")
    assert finalize(shortlisted, has_text=True).status == "accepted"
    assert finalize(shortlisted, has_text=False).status == "no_pdf"


@pytest.mark.parametrize("relevance", [0, 2])
def test_finalize_keeps_final_statuses(relevance: int) -> None:
    decision = judge(judgement(relevance), paper(), BRIEF, stage="abstract")
    assert finalize(decision, has_text=True) is decision


# --- coverage -------------------------------------------------------------------------------


def _j(key: str) -> ScreeningJudgement:
    return judgement(3, key=key)


def test_coverage_ok() -> None:
    check_coverage(["a", "b"], [_j("b"), _j("a")])


@pytest.mark.parametrize(
    ("returned", "missing", "unexpected", "duplicated"),
    [
        (["a"], ["b"], [], []),
        (["a", "b", "c"], [], ["c"], []),
        (["a", "a", "b"], [], [], ["a"]),
        (["c", "c"], ["a", "b"], ["c"], []),
    ],
)
def test_coverage_failures(
    returned: list[str], missing: list[str], unexpected: list[str], duplicated: list[str]
) -> None:
    with pytest.raises(ScreeningCoverageError) as caught:
        check_coverage(["a", "b"], [_j(k) for k in returned])
    error = caught.value
    assert (error.missing, error.unexpected, error.duplicated) == (missing, unexpected, duplicated)
    assert "exactly one judgement per paper" in str(error)


def test_extra_generic_subjects_are_dropped_by_judge() -> None:
    decision = judge(
        judgement(4, subjects=["rag", "maintenance"]),
        paper(),
        BRIEF,
        stage="abstract",
        extra_generic_subjects=["Maintenance"],
    )
    assert decision.subjects == ("rag",)
    assert decision.notes == ("dropped generic subjects: maintenance",)
