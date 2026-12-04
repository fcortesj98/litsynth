"""Deterministic screening rules: everything decided in plain Python, never by the model.

- `prefilter`: rejects papers from metadata alone, before any LLM call.
- `judge`: turns a model judgement into a decision (status from the score, consistency
  overrides, type, confidence, tier).
- `finalize`: settles a shortlisted paper once retrieval is done (``accepted`` or ``no_pdf``).
- `check_coverage`: a batch must return exactly one judgement per submitted paper.

See ``docs/screening-method.md`` and ``docs/adr/0008-screening-method.md``.
"""

import re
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

_NOT_RESEARCH_TITLE = re.compile(
    r"^\W*(erratum|errata|corrigendum|corrigenda|correction to\b|retraction\b|retracted\b"
    r"|withdrawn\b|expression of concern|editorial\b)",
    re.IGNORECASE,
)


def prefilter(paper: Paper, brief: ResearchBrief) -> ScreeningDecision | None:
    """Reject ``paper`` from metadata alone, or return ``None`` to send it to the model."""
    reason: str | None = None
    if brief.since is not None and paper.year is not None and paper.year < brief.since.year:
        reason = f"Published in {paper.year}, outside the period (since {brief.since})."
    elif paper.is_retracted:
        reason = "The paper is retracted."
    elif _NOT_RESEARCH_TITLE.match(paper.title):
        reason = "Erratum, retraction notice or editorial, not a research contribution."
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
) -> ScreeningDecision:
    """Derive the decision for one judgement. A score of 3-5 gives ``shortlisted``."""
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
        subjects=judgement.subjects,
        conditions=judgement.conditions,
        overrides=tuple(overrides),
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
