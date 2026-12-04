from typing import Any

import pytest
from pydantic import ValidationError

from litsynth.screening.models import (
    EXTRA_GENERIC_SUBJECTS,
    Conditions,
    ScreeningDecision,
    ScreeningJudgement,
    ScreeningOutputBatch,
    shorten,
)

ALL_YES = {
    "central_subject": "yes",
    "research_document": "yes",
    "verifiable_contribution": "yes",
    "domain_match": "yes",
}


def judgement(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "key": "doi:10.5555/a",
        "type": "paper",
        "subjects": ["predictive maintenance", "RAG"],
        "relevance": 4,
        "conditions": ALL_YES,
        "reason": "Proposes a retrieval method evaluated on maintenance logs.",
    }
    return data | overrides


def test_valid_judgement_normalizes_subjects() -> None:
    parsed = ScreeningJudgement.model_validate(
        judgement(subjects=["  Predictive   Maintenance ", "RAG"])
    )
    assert parsed.subjects == ("predictive maintenance", "rag")


def test_model_output_batch_parses_json() -> None:
    raw = '{"decisions": [' + ScreeningJudgement(**judgement()).model_dump_json() + "]}"
    assert len(ScreeningOutputBatch.model_validate_json(raw).decisions) == 1


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"status": "accepted"}, "Extra inputs"),
        ({"stage": "full"}, "Extra inputs"),
        ({"relevance": 6}, "less than or equal to 5"),
        ({"relevance": 2.5}, "integer"),
        ({"type": "news"}, "Input should be"),
        ({"reason": ""}, "at least 1"),
        ({"conditions": ALL_YES | {"domain_match": "maybe"}}, "Input should be"),
    ],
)
def test_invalid_judgements(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ScreeningJudgement.model_validate(judgement(**overrides))


def test_subjects_must_be_a_sequence() -> None:
    with pytest.raises(ValidationError, match="list of keywords"):
        ScreeningJudgement.model_validate(judgement(subjects=42))


def test_clean_answer_has_no_cleanup() -> None:
    assert ScreeningJudgement.model_validate(judgement()).cleanup == ()


@pytest.mark.parametrize(
    ("subjects", "expected", "note"),
    [
        ("RAG, maintenance; LLM", ("rag", "maintenance", "llm"), "split on commas"),
        (["rag", "Study", "methods"], ("rag",), "dropped generic subjects: study, methods"),
        (["rag", "RAG", " rag "], ("rag",), "dropped 2 duplicate subject(s)"),
        (["a", "b", "c", "d", "e"], ("a", "b", "c", "d"), "kept the first 4 of 5"),
        (["study", "", "  "], (), "dropped generic subjects: study"),
        (
            ["retrieval augmented generation for industrial maintenance"],
            ("retrieval augmented generation for\u2026",),
            "shortened 1 subject(s) to 40 characters",
        ),
    ],
)
def test_subjects_are_cleaned_not_rejected(
    subjects: object, expected: tuple[str, ...], note: str
) -> None:
    parsed = ScreeningJudgement.model_validate(judgement(subjects=subjects))
    assert parsed.subjects == expected
    assert any(note in entry for entry in parsed.cleanup)


def test_extra_generic_subjects_from_context() -> None:
    parsed = ScreeningJudgement.model_validate(
        judgement(subjects=["rag", "Maintenance"]),
        context={EXTRA_GENERIC_SUBJECTS: [" maintenance "]},
    )
    assert parsed.subjects == ("rag",)
    assert parsed.cleanup == ("dropped generic subjects: maintenance",)


def test_long_reason_is_shortened_at_a_word_boundary() -> None:
    parsed = ScreeningJudgement.model_validate(judgement(reason="word " * 60))
    assert len(parsed.reason) <= 200
    assert parsed.reason.endswith("word\u2026")
    assert parsed.cleanup == ("reason shortened to 200 characters",)


def test_cleanup_applies_inside_a_json_batch() -> None:
    raw = '{"decisions": [' + ScreeningJudgement(**judgement()).model_dump_json()[:-1]
    raw += ', "subjects": "rag, study"}]}'
    # The duplicate "subjects" key in this JSON keeps the last value, as JSON parsers do.
    (parsed,) = ScreeningOutputBatch.model_validate_json(raw).decisions
    assert parsed.subjects == ("rag",)
    assert len(parsed.cleanup) == 2


def test_shorten() -> None:
    assert shorten("short", 10) == "short"
    assert shorten("abcdefghijkl", 6) == "abcde\u2026"


def test_failed_conditions() -> None:
    conditions = Conditions.model_validate(
        ALL_YES | {"central_subject": "no", "domain_match": "unclear"}
    )
    assert conditions.failed() == ["central_subject"]


@pytest.mark.parametrize(
    ("status", "included"),
    [("accepted", True), ("no_pdf", True), ("shortlisted", False), ("ambiguous", False)],
)
def test_decision_inclusion(status: str, included: bool) -> None:
    decision = ScreeningDecision.model_validate(
        {
            "key": "k",
            "relevance": 3,
            "reason": "r",
            "status": status,
            "stage": "abstract",
            "decided_by": "model",
        }
    )
    assert decision.is_included is included


def test_subjects_default_to_empty_and_instances_pass_through() -> None:
    data = judgement()
    del data["subjects"]
    parsed = ScreeningJudgement.model_validate(data)
    assert (parsed.subjects, parsed.cleanup) == ((), ())
    assert ScreeningOutputBatch(decisions=(parsed,)).decisions == (parsed,)
