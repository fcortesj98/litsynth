"""The state carried through the pipeline graph."""

from pydantic import BaseModel, ConfigDict, Field

from litsynth.agents.stages import DEFAULT_MAX_RESULTS
from litsynth.core.models import Document, Evidence, Paper, Report, ResearchBrief
from litsynth.screening.models import ScreeningDecision, ScreeningStatus


class StopReason(BaseModel):
    """Why a run ended early. Results produced before the stop are kept in the state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    node: str
    message: str


class RunState(BaseModel):
    """Everything a run has produced so far. Each graph node returns the fields it updates."""

    model_config = ConfigDict(extra="forbid")

    brief: ResearchBrief
    max_results: int = Field(default=DEFAULT_MAX_RESULTS, ge=1)
    candidates: tuple[Paper, ...] = Field(default=(), description="Search results, as returned.")
    search_notes: tuple[str, ...] = Field(
        default=(), description="Sources that failed, were skipped or found nothing."
    )
    search_queries: tuple[str, ...] = Field(default=(), description="The queries run, in order.")
    queries_by_agent: dict[str, tuple[str, ...]] = Field(
        default_factory=dict,
        description="The same queries, by the name of the agent that ran them.",
    )
    papers: tuple[Paper, ...] = Field(default=(), description="Candidates after deduplication.")
    enrich_notes: tuple[str, ...] = Field(
        default=(), description="How many missing abstracts were found, and lookups that failed."
    )
    decisions: dict[str, ScreeningDecision] = Field(
        default_factory=dict, description="Screening decision per paper key."
    )
    earlier: frozenset[str] = Field(
        default=frozenset(), description="Keys of papers that an earlier run already reported."
    )
    full_text_tried: frozenset[str] = Field(
        default=frozenset(), description="Keys of papers no full text was found for, in any run."
    )
    documents: tuple[Document, ...] = Field(
        default=(), description="Text for included papers (retrieved, or the abstract)."
    )
    saved_texts: frozenset[str] = Field(
        default=frozenset(), description="Keys of papers whose full text an earlier run saved."
    )
    retrieve_notes: tuple[str, ...] = Field(
        default=(), description="Papers without full text and why, and routes left out."
    )
    excerpts: dict[str, str] = Field(
        default_factory=dict,
        description="What the full-text pass reads of each paper, by key; others in part.",
    )
    index_notes: tuple[str, ...] = Field(
        default=(), description="Why the passages could not be searched, if they could not."
    )
    evidence: tuple[Evidence, ...] = ()
    report: Report | None = None
    stopped: StopReason | None = None

    def papers_with(self, *statuses: ScreeningStatus) -> list[Paper]:
        """Papers whose decision has one of ``statuses``, in search order."""
        return [
            p
            for p in self.papers
            if (d := self.decisions.get(p.key)) is not None and d.status in statuses
        ]
