"""Reading the model's screening answer for one batch.

The answer is validated with the document labels (``D1``...) as keys, so coverage errors name
the labels the model saw; `LlmScreen` maps them back to paper keys afterwards. Any problem
raises `ValueError` with a short message that can be shown to the model in a repair request.
"""

from collections.abc import Sequence
from typing import Any

from pydantic import ValidationError

from litsynth.core.errors import ScreeningCoverageError
from litsynth.llm.answers import json_object
from litsynth.screening.models import ScreeningJudgement, ScreeningOutputBatch
from litsynth.screening.rules import check_coverage

MAX_ERRORS_SHOWN = 5


def _normalize_labels(data: Any) -> Any:
    """Labels written as `` d1 `` count as ``D1``."""
    decisions = data.get("decisions") if isinstance(data, dict) else None
    if isinstance(decisions, list):
        for decision in decisions:
            if isinstance(decision, dict) and isinstance(decision.get("key"), str):
                decision["key"] = decision["key"].strip().upper()
    return data


def _summary(error: ValidationError) -> str:
    problems = [
        f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
        for item in error.errors()[:MAX_ERRORS_SHOWN]
    ]
    more = error.error_count() - len(problems)
    return "; ".join(problems) + (f"; and {more} more" if more > 0 else "")


def parse_batch(content: str, labels: Sequence[str]) -> tuple[ScreeningJudgement, ...]:
    """One judgement per label, in the model's order; `ValueError` if the answer is unusable."""
    data = _normalize_labels(json_object(content))
    try:
        batch = ScreeningOutputBatch.model_validate(data)
    except ValidationError as error:
        raise ValueError(f"invalid decisions ({_summary(error)})") from error
    try:
        check_coverage(labels, batch.decisions)
    except ScreeningCoverageError as error:
        raise ValueError(str(error)) from error
    return batch.decisions
