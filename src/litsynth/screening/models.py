"""Screening models: what the model returns, and the decision derived from it in code.

The model returns a `ScreeningJudgement` (score, type, subjects, conditions, reason). It never
returns a status or a stage: `litsynth.screening.rules` derives them, together with the tier,
the confidence and any overrides, into a `ScreeningDecision`. See ``docs/screening-method.md``.
"""

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SourceType = Literal["paper", "preprint", "thesis", "blog", "other"]
Answer = Literal["yes", "no", "unclear"]
ScreeningStage = Literal["abstract", "full"]
#: ``shortlisted`` is interim: scored 3-5 on the abstract, final status set after retrieval.
ScreeningStatus = Literal["rejected", "ambiguous", "shortlisted", "accepted", "no_pdf"]
Tier = Literal["marginal", "full"]
Confidence = Literal["high", "medium", "low"]

MAX_SUBJECTS = 4
MAX_REASON_CHARS = 200
#: Words too generic to link a paper to a concept.
GENERIC_SUBJECTS = frozenset(
    {
        "analysis",
        "application",
        "applications",
        "approach",
        "article",
        "data",
        "framework",
        "method",
        "methods",
        "model",
        "models",
        "overview",
        "paper",
        "papers",
        "research",
        "result",
        "results",
        "study",
        "studies",
        "system",
        "systems",
        "technique",
        "techniques",
    }
)

_SPACES = re.compile(r"\s+")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class Conditions(_Model):
    """The evidence conditions, answered by the model. The period is checked in code."""

    central_subject: Answer = Field(
        description="The subject is the main object of the paper, not a mere mention."
    )
    research_document: Answer = Field(
        description="A research document or laboratory blog, not a product page or press release."
    )
    verifiable_contribution: Answer = Field(
        description="It brings something verifiable: method, benchmark, dataset, case study."
    )
    domain_match: Answer = Field(description="The application domain matches the subject.")

    def failed(self) -> list[str]:
        """Names of the conditions answered ``no``."""
        return [name for name, answer in self if answer == "no"]


def _normalize_subjects(value: Any) -> Any:
    if isinstance(value, str):
        raise ValueError("subjects must be a list of keywords, not a single string")
    if not isinstance(value, list | tuple):
        return value
    subjects = [_SPACES.sub(" ", str(s)).strip().lower() for s in value]
    if len(set(subjects)) != len(subjects):
        raise ValueError("subjects must not contain duplicates")
    generic = sorted(set(subjects) & GENERIC_SUBJECTS)
    if generic:
        raise ValueError(f"subjects are too generic: {', '.join(generic)}")
    return tuple(subjects)


class ScreeningJudgement(_Model):
    """One document's judgement, exactly as the model must return it."""

    key: str = Field(min_length=1, description="The paper key, copied from the batch.")
    type: SourceType
    subjects: tuple[str, ...] = Field(min_length=1, max_length=MAX_SUBJECTS)
    relevance: int = Field(ge=0, le=5)
    conditions: Conditions
    reason: str = Field(min_length=1, max_length=MAX_REASON_CHARS)

    @field_validator("subjects", mode="before")
    @classmethod
    def _check_subjects(cls, value: Any) -> Any:
        return _normalize_subjects(value)

    @field_validator("subjects")
    @classmethod
    def _check_subject_length(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not 1 <= len(s) <= 40 for s in value):
            raise ValueError("each subject must be 1 to 40 characters")
        return value


class ScreeningOutputBatch(_Model):
    """The model's whole answer for one batch: ``{"decisions": [...]}``."""

    decisions: tuple[ScreeningJudgement, ...]


class ScreeningDecision(_Model):
    """A judgement plus everything derived in code. ``decided_by='rules'`` means no LLM call."""

    key: str = Field(min_length=1)
    relevance: int = Field(ge=0, le=5)
    reason: str = Field(min_length=1)
    status: ScreeningStatus
    stage: ScreeningStage
    decided_by: Literal["model", "rules"]
    judged_type: SourceType | None = Field(default=None, description="The type the model returned.")
    type: SourceType | None = Field(
        default=None, description="The type used: metadata wins over the model when definitive."
    )
    confidence: Confidence | None = None
    tier: Tier | None = None
    subjects: tuple[str, ...] = ()
    conditions: Conditions | None = None
    overrides: tuple[str, ...] = Field(
        default=(), description="Why code changed the status the score alone would give."
    )

    @property
    def is_included(self) -> bool:
        """Accepted, or accepted on the abstract only because no text was available."""
        return self.status in ("accepted", "no_pdf")
