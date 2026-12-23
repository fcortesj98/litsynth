"""What earlier runs decided for one research brief, so a run adds to them (ADR 0018).

`BriefMemory` sits between the graph and the `PaperRegistry`. After the search, `recall` finds
the papers already judged for the same brief; at the end of the run, `save` stores every paper,
decision and query. Full texts are saved as soon as they are fetched, and reused for any brief
(ADR 0020). Plain Python, no LLM.
"""

import hashlib
import json
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass

from litsynth.core.dedupe import merge_papers
from litsynth.core.models import Document, Paper, ResearchBrief
from litsynth.screening.models import ScreeningDecision
from litsynth.storage.registry import PaperRegistry, StoredDecision, StoredText


def brief_key(brief: ResearchBrief) -> str:
    """The same for two briefs only if every field is the same.

    Unset fields are left out, so adding an optional field to `ResearchBrief` keeps old keys.
    """
    data = brief.model_dump(mode="json", exclude_defaults=True)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Recalled:
    """This run's papers together with what earlier runs decided. Sets hold paper keys."""

    papers: tuple[Paper, ...]
    decisions: dict[str, ScreeningDecision]
    #: Papers whose outcome an earlier run already reported.
    earlier: frozenset[str]
    full_text_tried: frozenset[str]


class BriefMemory:
    """The saved papers, decisions and queries of one brief.

    With ``fresh``, earlier decisions are ignored: every paper found, and every paper earlier
    runs kept or left for review, is judged again. Saved full texts are used all the same.
    """

    def __init__(
        self, registry: PaperRegistry, brief: ResearchBrief, *, fresh: bool = False
    ) -> None:
        self._registry = registry
        self._question = brief.question
        self._key = brief_key(brief)
        self._fresh = fresh
        self._run_id: str | None = None

    def _run(self) -> str:
        """The run in the registry, created the first time something is saved."""
        if self._run_id is None:
            self._run_id = self._registry.start_run(self._question)
        return self._run_id

    def queries(self) -> dict[str, tuple[str, ...]]:
        """The queries each search agent already ran for this brief, oldest first."""
        return self._registry.queries(self._key)

    def recall(self, papers: Iterable[Paper]) -> Recalled:
        """``papers`` merged with their stored versions, then the papers earlier runs kept."""
        found = list(papers)
        stored = self._registry.decisions(self._key)
        merged: dict[str, Paper] = {}
        judged: dict[str, StoredDecision] = {}

        def add(paper: Paper, earlier: StoredDecision | None) -> None:
            if paper.key in merged:  # two records that turn out to be one paper
                paper = merge_papers([merged[paper.key], paper])
            merged[paper.key] = paper
            if earlier is not None:
                judged.setdefault(paper.key, earlier)

        seen: set[int] = set()
        for paper, match in zip(found, self._registry.match(found), strict=True):
            if match is None:
                add(paper, None)
            else:
                paper_id, known = match
                seen.add(paper_id)
                add(merge_papers([known, paper]), stored.get(paper_id))
        for paper_id, earlier in stored.items():
            if paper_id not in seen and earlier.decision.status != "rejected":
                add(earlier.paper, earlier)

        reusable = {
            key: earlier.decision.model_copy(update={"key": key})
            for key, earlier in judged.items()
            if not self._fresh and not _outdated(earlier, merged[key])
        }
        return Recalled(
            papers=tuple(merged.values()),
            decisions=reusable,
            # A shortlisted paper comes from a run that stopped before reporting it.
            earlier=frozenset(k for k, e in judged.items() if e.decision.status != "shortlisted"),
            full_text_tried=frozenset(
                k for k, e in judged.items() if k in reusable and e.full_text_tried
            ),
        )

    def texts(self, papers: Iterable[Paper]) -> dict[str, Document]:
        """The saved full texts of ``papers``, by paper key."""
        listed = list(papers)
        ids = {
            paper.key: match[0]
            for paper, match in zip(listed, self._registry.match(listed), strict=True)
            if match is not None
        }
        stored = self._registry.texts(ids.values())
        return {
            key: Document(
                paper_key=key,
                status="full_text",
                text=stored[paper_id].parsed.text,
                route=stored[paper_id].route,
                sections=stored[paper_id].parsed.sections,
                page_starts=stored[paper_id].parsed.page_starts,
            )
            for key, paper_id in ids.items()
            if paper_id in stored
        }

    def save_texts(self, papers: Iterable[Paper], documents: Iterable[Document]) -> None:
        """Save the full texts among ``documents`` with their ``papers``."""
        texts = {d.paper_key: d for d in documents if d.status == "full_text"}
        listed = [paper for paper in papers if paper.key in texts]
        if not listed:
            return
        results = self._registry.record(listed, self._run())
        self._registry.save_texts(
            {
                result.paper_id: StoredText(
                    parsed=texts[paper.key].parsed, route=texts[paper.key].route or "unknown"
                )
                for paper, result in zip(listed, results, strict=True)
            }
        )

    def save(
        self,
        papers: Iterable[Paper],
        decisions: Mapping[str, ScreeningDecision],
        full_text_tried: Collection[str],
        queries: Mapping[str, Iterable[str]],
    ) -> None:
        """Store the run's papers, the decision on each one that has one, and its queries."""
        listed = list(papers)
        run_id = self._run()
        rows: dict[int, StoredDecision] = {}
        for paper, result in zip(listed, self._registry.record(listed, run_id), strict=True):
            decision = decisions.get(paper.key)
            if decision is not None:
                row = StoredDecision(
                    paper=paper,
                    decision=decision,
                    had_abstract=bool(paper.abstract),
                    full_text_tried=paper.key in full_text_tried or decision.stage == "full",
                )
                rows.setdefault(result.paper_id, row)
        self._registry.save_decisions(self._key, run_id, rows)
        self._registry.save_queries(self._key, run_id, queries)


def _outdated(earlier: StoredDecision, paper: Paper) -> bool:
    """An abstract is known now, and the decision was made without one."""
    return bool(
        paper.abstract and not earlier.had_abstract and earlier.decision.stage == "abstract"
    )
