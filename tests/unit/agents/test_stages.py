import pytest
from pydantic import ValidationError

from litsynth.agents.stages import STAGES, ScreenInput, stage
from litsynth.core.models import ResearchBrief


def test_stage_order() -> None:
    assert [s.name for s in STAGES] == [
        "search",
        "enrich",
        "screen",
        "retrieve",
        "extract",
        "synthesize",
        "verify",
    ]


@pytest.mark.parametrize("spec", STAGES, ids=lambda s: s.name)
def test_stage_models_are_strict_and_have_schemas(spec: object) -> None:
    for model in (spec.input_model, spec.output_model):  # type: ignore[attr-defined]
        assert model.model_config.get("extra") == "forbid"
        assert model.model_json_schema()["type"] == "object"


def test_stage_lookup() -> None:
    assert stage("screen").input_model is ScreenInput
    with pytest.raises(KeyError, match="unknown stage 'review'"):
        stage("review")


def test_screen_batch_must_not_be_empty() -> None:
    with pytest.raises(ValidationError, match="at least 1"):
        ScreenInput(brief=ResearchBrief(question="q"), stage="abstract", items=())
