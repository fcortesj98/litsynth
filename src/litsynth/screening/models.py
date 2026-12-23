"""Screening models: what the model returns, and the decision derived from it in code.

The model returns a `ScreeningJudgement` (score, type, subjects, conditions, reason). It never
returns a status or a stage: `litsynth.screening.rules` derives them, together with the tier,
the confidence and any overrides, into a `ScreeningDecision`. See ``docs/screening-method.md``.
"""

import re
from collections.abc import Iterable
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    PrivateAttr,
    ValidationInfo,
    model_validator,
)

SourceType = Literal["paper", "preprint", "thesis", "blog", "other"]
Answer = Literal["yes", "no", "unclear"]
ScreeningStage = Literal["abstract", "full"]
#: ``shortlisted`` is interim: scored 3-5 on the abstract, final status set after retrieval.
ScreeningStatus = Literal["rejected", "ambiguous", "shortlisted", "accepted", "no_pdf"]
Tier = Literal["marginal", "full"]
Confidence = Literal["high", "medium", "low"]

MAX_SUBJECTS = 4
MAX_SUBJECT_CHARS = 40
#: Most characters of a full text that the model reads per document.
MAX_EXCERPT_CHARS = 12_000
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

#: Validation-context key for extra generic subjects (e.g. from ``config/pipeline.yaml``).
EXTRA_GENERIC_SUBJECTS = "extra_generic_subjects"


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


def shorten(text: str, limit: int) -> str:
    """``text`` cut at a word boundary to at most ``limit`` characters, ending with an ellipsis."""
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:.") + "…"


def clean_subjects(
    value: Any, extra_generic: Iterable[str] = ()
) -> tuple[tuple[str, ...], list[str]]:
    """Normalize the model's subjects instead of rejecting them; return them with notes.

    Lowercases and collapses spaces, splits a single string on commas or semicolons, shortens
    long keywords, drops generic words and duplicates, and keeps the first `MAX_SUBJECTS`.
    Only a value that is neither a string nor a list is an error.
    """
    notes: list[str] = []
    if isinstance(value, str):
        value = re.split(r"[,;]", value)
        notes.append("subjects returned as one string; split on commas")
    if not isinstance(value, list | tuple):
        raise ValueError("subjects must be a list of keywords")
    generic = GENERIC_SUBJECTS | {s.strip().lower() for s in extra_generic}
    kept: list[str] = []
    dropped: list[str] = []
    duplicates = shortened = 0
    for raw in value:
        subject = _SPACES.sub(" ", str(raw)).strip().lower()
        if not subject:
            continue
        if len(subject) > MAX_SUBJECT_CHARS:
            subject = shorten(subject, MAX_SUBJECT_CHARS)
            shortened += 1
        if subject in generic:
            dropped.append(subject)
        elif subject in kept:
            duplicates += 1
        else:
            kept.append(subject)
    if dropped:
        notes.append(f"dropped generic subjects: {', '.join(dropped)}")
    if duplicates:
        notes.append(f"dropped {duplicates} duplicate subject(s)")
    if shortened:
        notes.append(f"shortened {shortened} subject(s) to {MAX_SUBJECT_CHARS} characters")
    if len(kept) > MAX_SUBJECTS:
        notes.append(f"kept the first {MAX_SUBJECTS} of {len(kept)} subjects")
        kept = kept[:MAX_SUBJECTS]
    return tuple(kept), notes


class ScreeningJudgement(_Model):
    """One document's judgement, as the model returns it.

    Strict on what defines the decision (``key``, ``type``, ``relevance``, ``conditions``, and
    no ``status`` or ``stage`` field). Lenient on cosmetic fields: subjects and an over-long
    reason are cleaned up rather than rejected, and each cleanup is listed in `cleanup`.
    Extra generic subjects can be passed in the validation context under
    `EXTRA_GENERIC_SUBJECTS`.
    """

    key: str = Field(min_length=1, description="The paper key, copied from the batch.")
    type: SourceType
    subjects: tuple[str, ...] = Field(default=(), max_length=MAX_SUBJECTS)
    relevance: int = Field(ge=0, le=5)
    conditions: Conditions
    reason: str = Field(min_length=1, max_length=MAX_REASON_CHARS)

    _cleanup: tuple[str, ...] = PrivateAttr(default=())

    @model_validator(mode="wrap")
    @classmethod
    def _clean(
        cls, data: Any, handler: ModelWrapValidatorHandler[Self], info: ValidationInfo
    ) -> Self:
        notes: list[str] = []
        if isinstance(data, dict):
            data = dict(data)
            if "subjects" in data:
                extra = (info.context or {}).get(EXTRA_GENERIC_SUBJECTS, ())
                data["subjects"], subject_notes = clean_subjects(data["subjects"], extra)
                notes.extend(subject_notes)
            reason = data.get("reason")
            if isinstance(reason, str) and len(reason.strip()) > MAX_REASON_CHARS:
                data["reason"] = shorten(reason.strip(), MAX_REASON_CHARS)
                notes.append(f"reason shortened to {MAX_REASON_CHARS} characters")
        judgement = handler(data)
        if notes:
            judgement._cleanup = (*judgement._cleanup, *notes)
        return judgement

    @property
    def cleanup(self) -> tuple[str, ...]:
        """Cleanups applied to the model's answer during validation."""
        return self._cleanup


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
    notes: tuple[str, ...] = Field(
        default=(), description="Cleanups applied to the model's answer (subjects, reason)."
    )

    @property
    def is_included(self) -> bool:
        """Accepted, or accepted on the abstract only because no text was available."""
        return self.status in ("accepted", "no_pdf")
