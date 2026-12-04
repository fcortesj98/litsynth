from typing import Any

import pytest
from pydantic import ValidationError

from litsynth.screening.models import (
    Conditions,
    ScreeningDecision,
    ScreeningJudgement,
    ScreeningOutputBatch,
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
        ({"subjects": "rag"}, "not a single string"),
        ({"subjects": []}, "at least 1"),
        ({"subjects": ["a", "b", "c", "d", "e"]}, "at most 4"),
        ({"subjects": ["rag", "RAG"]}, "duplicates"),
        ({"subjects": ["rag", "Study"]}, "too generic: study"),
        ({"subjects": ["x" * 41]}, "1 to 40"),
        ({"relevance": 6}, "less than or equal to 5"),
        ({"relevance": 2.5}, "integer"),
        ({"type": "news"}, "Input should be"),
        ({"reason": "x" * 201}, "at most 200"),
        ({"reason": ""}, "at least 1"),
        ({"conditions": ALL_YES | {"domain_match": "maybe"}}, "Input should be"),
    ],
)
def test_invalid_judgements(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ScreeningJudgement.model_validate(judgement(**overrides))


def test_subjects_must_be_a_sequence() -> None:
    with pytest.raises(ValidationError):
        ScreeningJudgement.model_validate(judgement(subjects=42))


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
