"""Deterministic screening rules: everything decided in plain Python, never by the model.

- `prefilter`: rejects papers from metadata alone, before any LLM call.
- `judge`: turns a model judgement into a decision (status from the score, consistency
  overrides, type, confidence, tier).
- `finalize`: settles a shortlisted paper once retrieval is done (``accepted`` or ``no_pdf``).
- `check_coverage`: a batch must return exactly one judgement per submitted paper.

See ``docs/screening-method.md`` and ``docs/adr/0008-screening-method.md``.
"""

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence

from litsynth.core.errors import ScreeningCoverageError
from litsynth.core.models import Paper, ResearchBrief
from litsynth.screening.models import (
    Confidence,
    ScreeningDecision,
    ScreeningJudgement,
    ScreeningStage,
    ScreeningStatus,
    SourceType,
    Tier,
    clean_subjects,
)

#: Lowest score that is shortlisted for full-text reading.
SHORTLIST_MIN = 3

CONFIDENCE: dict[SourceType, Confidence] = {
    "paper": "high",
    "preprint": "medium",
    "thesis": "medium",
    "blog": "low",
    "other": "low",
}

#: Publication types (as normalized by `Paper`) that are never research contributions.
NON_RESEARCH_TYPES = frozenset(
    {
        "correction",
        "corrigendum",
        "editorial",
        "erratum",
        "expression_of_concern",
        "retraction",
        "retraction_notice",
        "withdrawal",
    }
)

#: A title-only match rejects a paper only if its abstract is shorter than this (in words):
#: real errata and editorials rarely have one, so a paper with a real abstract goes to the model.
SUBSTANTIAL_ABSTRACT_WORDS = 50

_NOT_RESEARCH_TITLE = re.compile(
    r"^(?:erratum|errata|corrigendum|corrigenda|correction|notice of retraction"
    r"|retraction notice|retraction note|retraction|retracted article|retracted|withdrawal"
    r"|withdrawn|expression of concern|editorial note|editorial|rectificatif|berichtigung"
    r"|fe de erratas?|correcci\u00f3n|corre\u00e7\u00e3o)"
    r"(?:\s*[:.\])\-\u2013\u2014\"'\u201d\u2019\u00bb]|\s+(?:to|of|for|on|zu|au|de)\b|$)",
    re.IGNORECASE,
)
_MARKUP = re.compile(r"<[^>]+>")
_LEADING_PUNCTUATION = re.compile(r"^[\W_]+")
_SPACES = re.compile(r"\s+")


def normalize_title(title: str) -> str:
    """Title prepared for pattern matching: NFKC, no markup, no leading brackets or quotes."""
    text = _MARKUP.sub(" ", unicodedata.normalize("NFKC", title))
    return _SPACES.sub(" ", _LEADING_PUNCTUATION.sub("", text)).strip()


def looks_like_non_research_title(title: str) -> bool:
    """True if the title starts like an erratum, retraction notice or editorial."""
    return _NOT_RESEARCH_TITLE.match(normalize_title(title)) is not None


def _has_substantial_abstract(paper: Paper) -> bool:
    return len((paper.abstract or "").split()) >= SUBSTANTIAL_ABSTRACT_WORDS


def prefilter(
    paper: Paper, brief: ResearchBrief, *, title_rule: bool = True
) -> ScreeningDecision | None:
    """Reject ``paper`` from metadata alone, or return ``None`` to send it to the model.

    Only near-certain cases are rejected, because a wrong rejection is never reviewed: the
    period, a retraction flag, a non-research publication type, and (if ``title_rule``) a
    title that starts like an erratum or editorial on a paper without a substantial abstract.
    """
    reason: str | None = None
    if brief.since is not None and paper.year is not None and paper.year < brief.since.year:
        reason = f"Published in {paper.year}, outside the period (since {brief.since})."
    elif paper.is_retracted:
        reason = "The paper is retracted."
    elif paper.publication_type in NON_RESEARCH_TYPES:
        reason = f"Publication type '{paper.publication_type}' is not a research contribution."
    elif (
        title_rule
        and looks_like_non_research_title(paper.title)
        and not _has_substantial_abstract(paper)
    ):
        reason = "Title marks an erratum, retraction notice or editorial, with no abstract."
    if reason is None:
        return None
    return ScreeningDecision(
        key=paper.key,
        relevance=0,
        reason=reason,
        status="rejected",
        stage="abstract",
        decided_by="rules",
    )


def effective_type(paper: Paper, judged: SourceType) -> SourceType:
    """The model's type, unless the metadata settles it."""
    if paper.is_peer_reviewed:
        return "paper"
    if paper.ids.arxiv and not paper.ids.doi and not paper.venue:
        return "preprint"
    return judged


def tier_for(relevance: int) -> Tier | None:
    if relevance >= 4:
        return "full"
    if relevance == SHORTLIST_MIN:
        return "marginal"
    return None


def judge(
    judgement: ScreeningJudgement,
    paper: Paper,
    brief: ResearchBrief,
    *,
    stage: ScreeningStage,
    extra_generic_subjects: Iterable[str] = (),
) -> ScreeningDecision:
    """Derive the decision for one judgement. A score of 3-5 gives ``shortlisted``.

    ``extra_generic_subjects`` (from ``config/pipeline.yaml``) are dropped from the subjects.
    """
    if judgement.key != paper.key:
        raise ValueError(f"judgement for {judgement.key!r} applied to paper {paper.key!r}")
    relevance = judgement.relevance
    status: ScreeningStatus = (
        "rejected" if relevance <= 1 else "ambiguous" if relevance == 2 else "shortlisted"
    )
    overrides: list[str] = []

    failed = judgement.conditions.failed()
    if failed and relevance >= 2:
        status = "rejected"
        overrides.append(f"condition not met: {', '.join(failed)}")
    elif status == "shortlisted":
        if judgement.conditions.central_subject == "unclear":
            status = "ambiguous"
            overrides.append("centrality of the subject is unclear")
        elif brief.since is not None and paper.year is None:
            status = "ambiguous"
            overrides.append("publication year unknown, so the period cannot be checked")

    subjects, extra_notes = clean_subjects(judgement.subjects, extra_generic_subjects)
    notes = [*judgement.cleanup, *extra_notes]
    if not subjects:
        fallback = [value for value in (brief.subject, brief.domain) if value]
        subjects = clean_subjects(fallback)[0]
        notes.append(
            "no specific subject returned; used the brief's subject"
            if subjects
            else "no specific subject returned"
        )

    source_type = effective_type(paper, judgement.type)
    return ScreeningDecision(
        key=judgement.key,
        relevance=relevance,
        reason=judgement.reason,
        status=status,
        stage=stage,
        decided_by="model",
        judged_type=judgement.type,
        type=source_type,
        confidence=CONFIDENCE[source_type],
        tier=tier_for(relevance) if status == "shortlisted" else None,
        subjects=subjects,
        conditions=judgement.conditions,
        overrides=tuple(overrides),
        notes=tuple(notes),
    )


def finalize(decision: ScreeningDecision, *, has_text: bool) -> ScreeningDecision:
    """Settle a shortlisted paper after retrieval; other statuses are already final."""
    if decision.status != "shortlisted":
        return decision
    return decision.model_copy(update={"status": "accepted" if has_text else "no_pdf"})


def check_coverage(submitted: Sequence[str], judgements: Iterable[ScreeningJudgement]) -> None:
    """Raise `ScreeningCoverageError` unless each submitted key has exactly one judgement."""
    counts = Counter(j.key for j in judgements)
    expected = set(submitted)
    missing = [key for key in submitted if key not in counts]
    unexpected = sorted(key for key in counts if key not in expected)
    duplicated = sorted(key for key, n in counts.items() if n > 1 and key in expected)
    if missing or unexpected or duplicated:
        raise ScreeningCoverageError(missing, unexpected, duplicated)
