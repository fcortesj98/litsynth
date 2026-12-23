"""How well the screening agent's shortlist matches a golden set's labels.

The papers go through the pipeline's own pre-filter and abstract pass, so the eval measures
what a run would do, statuses and overrides included.
"""

from pydantic import BaseModel, ConfigDict

from litsynth.agents.base import Agent
from litsynth.agents.pipeline import ScreeningSettings
from litsynth.core.errors import GoldenSetError
from litsynth.evals.golden import GoldenSet
from litsynth.graph.nodes import PipelineNodes
from litsynth.graph.state import RunState
from litsynth.screening.models import ScreeningDecision


def _ratio(part: int, whole: int) -> float | None:
    return part / whole if whole else None


class ScreeningScores(BaseModel):
    """Counts of papers by label and by what screening did with them."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    relevant_shortlisted: int = 0
    relevant_ambiguous: int = 0
    relevant_rejected: int = 0
    irrelevant_shortlisted: int = 0
    irrelevant_ambiguous: int = 0
    irrelevant_rejected: int = 0

    @property
    def relevant(self) -> int:
        return self.relevant_shortlisted + self.relevant_ambiguous + self.relevant_rejected

    @property
    def precision(self) -> float | None:
        """Share of shortlisted papers that are relevant."""
        shortlisted = self.relevant_shortlisted + self.irrelevant_shortlisted
        return _ratio(self.relevant_shortlisted, shortlisted)

    @property
    def recall(self) -> float | None:
        """Share of relevant papers that were shortlisted."""
        return _ratio(self.relevant_shortlisted, self.relevant)

    @property
    def recall_with_review(self) -> float | None:
        """Share of relevant papers not lost: shortlisted, or listed for human review."""
        return _ratio(self.relevant_shortlisted + self.relevant_ambiguous, self.relevant)


async def screen_abstracts(
    golden: GoldenSet, agent: Agent, settings: ScreeningSettings
) -> dict[str, ScreeningDecision]:
    """The decision per paper key after the pre-filter and the abstract pass."""
    nodes = PipelineNodes({"screen": agent}, settings).all()
    state = RunState(brief=golden.brief, papers=tuple(entry.paper for entry in golden.papers))
    for name in ("prefilter", "screen_abstract"):
        state = state.model_copy(update=await nodes[name](state))
    if state.stopped is not None:
        raise GoldenSetError(f"the eval stopped early: {state.stopped.message}")
    return state.decisions


def score(labels: dict[str, bool], decisions: dict[str, ScreeningDecision]) -> ScreeningScores:
    counts = dict.fromkeys(ScreeningScores.model_fields, 0)
    for key, relevant in labels.items():
        label = "relevant" if relevant else "irrelevant"
        counts[f"{label}_{decisions[key].status}"] += 1
    return ScreeningScores(**counts)


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def report(golden: GoldenSet, decisions: dict[str, ScreeningDecision]) -> str:
    """The scores, then every paper whose status disagrees with its label."""
    labels = golden.labels
    s = score(labels, decisions)
    lines = [
        f"Golden set {golden.name!r}: {len(labels)} papers, {s.relevant} relevant",
        f"Precision {_percent(s.precision)} | recall {_percent(s.recall)} | "
        f"recall counting papers left for human review {_percent(s.recall_with_review)}",
        "             shortlisted  ambiguous  rejected",
        f"relevant     {s.relevant_shortlisted:>11}  {s.relevant_ambiguous:>9}  "
        f"{s.relevant_rejected:>8}",
        f"not relevant {s.irrelevant_shortlisted:>11}  {s.irrelevant_ambiguous:>9}  "
        f"{s.irrelevant_rejected:>8}",
    ]
    for entry in golden.papers:
        decision = decisions[entry.paper.key]
        expected = "shortlisted" if labels[entry.paper.key] else "rejected"
        if decision.status != expected:
            why = "; ".join((decision.reason, *decision.overrides))
            lines.append(
                f"- label {'yes' if labels[entry.paper.key] else 'no'}, got {decision.status} "
                f"(score {decision.relevance}): {entry.paper.title}\n    {why}"
            )
    return "\n".join(lines)
