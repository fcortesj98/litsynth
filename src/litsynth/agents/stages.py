"""Pipeline stages and their typed contracts.

The graph runs a fixed sequence of stages. ``config/pipeline.yaml`` names the agent for each
stage, and that agent must take the stage's input model and return its output model (or a
subclass of it). See ``docs/adr/0007-pipeline-stages.md``.
"""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from litsynth.core.models import Document, Evidence, Paper, Report, ResearchBrief
from litsynth.screening.models import ScreeningJudgement, ScreeningStage

StageName = Literal["search", "enrich", "screen", "retrieve", "extract", "synthesize", "verify"]


#: Most results per source and run, split across the queries a source runs.
DEFAULT_MAX_RESULTS = 100


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SearchInput(_Model):
    brief: ResearchBrief
    max_results: int = Field(default=DEFAULT_MAX_RESULTS, ge=1)
    earlier_queries: dict[str, tuple[str, ...]] = Field(
        default_factory=dict,
        description="Queries earlier runs for the same brief ran, by agent name, oldest first.",
    )


class SearchOutput(_Model):
    papers: tuple[Paper, ...] = ()
    notes: tuple[str, ...] = Field(
        default=(), description="Sources that failed, were skipped or found nothing."
    )
    queries: tuple[str, ...] = Field(default=(), description="The queries run, in order.")
    queries_by_agent: dict[str, tuple[str, ...]] = Field(
        default_factory=dict, description="Set by a `SearchGroup`: the queries of each agent."
    )


class EnrichInput(_Model):
    papers: tuple[Paper, ...] = Field(description="Papers without an abstract, to be screened.")


class EnrichOutput(_Model):
    abstracts: dict[str, str] = Field(default_factory=dict, description="Abstract by paper key.")
    notes: tuple[str, ...] = Field(default=(), description="Lookups that failed or were left out.")


class ScreenItem(_Model):
    """A paper to judge, with its text or an excerpt of it on the full-text pass."""

    paper: Paper
    text: str | None = None


class ScreenInput(_Model):
    """One batch. ``stage`` says whether the items carry abstracts only or full text."""

    brief: ResearchBrief
    stage: ScreeningStage
    items: tuple[ScreenItem, ...] = Field(min_length=1)


class ScreenOutput(_Model):
    """Exactly one judgement per item; coverage is checked by the graph."""

    judgements: tuple[ScreeningJudgement, ...]


class RetrieveInput(_Model):
    papers: tuple[Paper, ...] = Field(description="The shortlist only, highest score first.")


class RetrieveOutput(_Model):
    documents: tuple[Document, ...] = ()
    notes: tuple[str, ...] = Field(
        default=(), description="Papers without full text and why, and routes left out."
    )


class ExtractInput(_Model):
    brief: ResearchBrief
    papers: tuple[Paper, ...]
    documents: tuple[Document, ...]


class ExtractOutput(_Model):
    evidence: tuple[Evidence, ...] = ()


class SynthesizeInput(_Model):
    brief: ResearchBrief
    papers: tuple[Paper, ...]
    evidence: tuple[Evidence, ...]


class SynthesizeOutput(_Model):
    report: Report


class VerifyInput(_Model):
    report: Report
    evidence: tuple[Evidence, ...]
    documents: tuple[Document, ...]


class VerifyOutput(_Model):
    """The report with each claim's verification status set."""

    report: Report


@dataclass(frozen=True, slots=True)
class Stage:
    name: StageName
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    #: Whether ``config/pipeline.yaml`` may leave the stage out.
    optional: bool = False


#: The stages in pipeline order.
STAGES: tuple[Stage, ...] = (
    Stage("search", SearchInput, SearchOutput),
    Stage("enrich", EnrichInput, EnrichOutput, optional=True),
    Stage("screen", ScreenInput, ScreenOutput),
    Stage("retrieve", RetrieveInput, RetrieveOutput),
    Stage("extract", ExtractInput, ExtractOutput),
    Stage("synthesize", SynthesizeInput, SynthesizeOutput),
    Stage("verify", VerifyInput, VerifyOutput),
)


def stage(name: str) -> Stage:
    for candidate in STAGES:
        if candidate.name == name:
            return candidate
    raise KeyError(f"unknown stage {name!r}; stages: {[s.name for s in STAGES]}")
