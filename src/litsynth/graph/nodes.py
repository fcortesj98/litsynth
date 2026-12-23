"""Graph nodes. Agents do the stage work; batching, coverage and screening rules are plain Python.

Every node returns only the state fields it updates. A `BudgetExceededError` is turned into
``stopped`` so the run ends cleanly with its partial results; other errors propagate.
"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from functools import wraps
from typing import Any, Protocol

from litsynth.agents.base import Agent
from litsynth.agents.pipeline import ScreeningSettings
from litsynth.agents.stages import (
    EnrichInput,
    EnrichOutput,
    ExtractInput,
    ExtractOutput,
    RetrieveInput,
    RetrieveOutput,
    ScreenInput,
    ScreenItem,
    ScreenOutput,
    SearchInput,
    SearchOutput,
    StageName,
    SynthesizeInput,
    SynthesizeOutput,
    VerifyInput,
    VerifyOutput,
)
from litsynth.core.dedupe import deduplicate
from litsynth.core.errors import BudgetExceededError, RegistryError, RetrievalError
from litsynth.core.models import Document, Paper, ResearchBrief
from litsynth.graph.state import RunState, StopReason
from litsynth.retrieval.excerpts import ExcerptMaker
from litsynth.screening.models import ScreeningDecision, ScreeningStage
from litsynth.screening.rules import check_coverage, finalize, judge, prefilter
from litsynth.storage.memory import BriefMemory

Update = dict[str, Any]


class Node(Protocol):
    """A graph node: takes the state, returns the fields it updates."""

    def __call__(self, state: RunState) -> Awaitable[Update]: ...


def _batches[T](items: Sequence[T], size: int) -> list[Sequence[T]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _stoppable(name: str, node: Callable[[RunState, Update], Awaitable[Update]]) -> Node:
    """Run ``node``; on a budget stop, keep the partial ``update`` and record the stop."""

    @wraps(node)
    async def run(state: RunState) -> Update:
        update: Update = {}
        try:
            return await node(state, update)
        except BudgetExceededError as error:
            return update | {"stopped": StopReason(node=name, message=str(error))}

    return run


class PipelineNodes:
    """The node functions of one run, bound to its agents and screening settings."""

    def __init__(
        self,
        agents: dict[StageName, Agent],
        screening: ScreeningSettings,
        memory: BriefMemory | None = None,
        excerpts: ExcerptMaker | None = None,
    ) -> None:
        self.agents = agents
        self.screening = screening
        self.memory = memory
        self.excerpts = excerpts

    def all(self) -> dict[str, Node]:
        return {
            "search": _stoppable("search", self._search),
            "dedupe": _stoppable("dedupe", self._dedupe),
            "recall": _stoppable("recall", self._recall),
            "prefilter": _stoppable("prefilter", self._prefilter),
            "enrich": _stoppable("enrich", self._enrich),
            "screen_abstract": _stoppable("screen_abstract", self._screen_abstract),
            "retrieve": _stoppable("retrieve", self._retrieve),
            "index": _stoppable("index", self._index),
            "screen_full": _stoppable("screen_full", self._screen_full),
            "extract": _stoppable("extract", self._extract),
            "synthesize": _stoppable("synthesize", self._synthesize),
            "verify": _stoppable("verify", self._verify),
        }

    async def _search(self, state: RunState, update: Update) -> Update:
        earlier = await asyncio.to_thread(self.memory.queries) if self.memory else {}
        data = SearchInput(
            brief=state.brief, max_results=state.max_results, earlier_queries=earlier
        )
        agent = self.agents["search"]
        output = await agent(data)
        assert isinstance(output, SearchOutput)  # noqa: S101 - guaranteed by BaseAgent/check_pipeline
        return {
            "candidates": output.papers,
            "search_notes": output.notes,
            "search_queries": output.queries,
            "queries_by_agent": output.queries_by_agent or {agent.name: output.queries},
        }

    async def _dedupe(self, state: RunState, update: Update) -> Update:
        return {"papers": tuple(deduplicate(state.candidates))}

    async def _recall(self, state: RunState, update: Update) -> Update:
        """Fill in the decisions of earlier runs, and add the papers those runs kept."""
        if self.memory is None:
            return update
        known = await asyncio.to_thread(self.memory.recall, state.papers)
        return {
            "papers": known.papers,
            "decisions": known.decisions,
            "earlier": known.earlier,
            "full_text_tried": known.full_text_tried,
        }

    async def _prefilter(self, state: RunState, update: Update) -> Update:
        decisions = dict(state.decisions)
        for paper in state.papers:
            if paper.key in decisions:
                continue
            decision = prefilter(paper, state.brief, title_rule=self.screening.title_rule)
            if decision is not None:
                decisions[paper.key] = decision
        return {"decisions": decisions}

    async def _enrich(self, state: RunState, update: Update) -> Update:
        """Fill in missing abstracts of the papers left to screen; never replaces one."""
        missing = [p for p in state.papers if p.key not in state.decisions and not p.abstract]
        if not missing:
            return update
        found: dict[str, str] = {}
        notes: tuple[str, ...] = ()
        if "enrich" in self.agents:
            output = await self.agents["enrich"](EnrichInput(papers=tuple(missing)))
            assert isinstance(output, EnrichOutput)  # noqa: S101
            keys = {p.key for p in missing}
            found = {k: text for k, text in output.abstracts.items() if k in keys and text}
            notes = output.notes
        left = len(missing) - len(found)
        summary = (
            f"{len(found)} of {len(missing)} missing abstracts found; screened without one: {left}"
        )
        papers = tuple(
            p.model_copy(update={"abstract": found[p.key]}) if p.key in found else p
            for p in state.papers
        )
        return {"papers": papers, "enrich_notes": (*notes, summary)}

    async def _screen(
        self,
        state: RunState,
        update: Update,
        items: list[ScreenItem],
        stage: ScreeningStage,
        batch_size: int,
    ) -> dict[str, ScreeningDecision]:
        """Screen ``items`` in batches, up to ``concurrent_batches`` at a time.

        After a failure (or a budget stop) no new batch starts. Batches already sent finish, and
        their decisions are kept in ``update``; then the error is raised.
        """
        decisions = dict(state.decisions)
        update["decisions"] = decisions
        limit = asyncio.Semaphore(self.screening.concurrent_batches)
        halted = False

        async def run(batch: Sequence[ScreenItem]) -> dict[str, ScreeningDecision]:
            nonlocal halted
            async with limit:
                if halted:
                    return {}
                try:
                    return await self._screen_batch(state.brief, stage, batch)
                except Exception:
                    halted = True
                    raise

        outcomes = await asyncio.gather(
            *(run(batch) for batch in _batches(items, batch_size)), return_exceptions=True
        )
        errors: list[BaseException] = []
        for outcome in outcomes:  # in batch order, whichever finished first
            if isinstance(outcome, BaseException):
                errors.append(outcome)
            else:
                decisions.update(outcome)
        if errors:  # a real failure must not pass for a clean budget stop
            raise next((e for e in errors if not isinstance(e, BudgetExceededError)), errors[0])
        return decisions

    async def _screen_batch(
        self, brief: ResearchBrief, stage: ScreeningStage, batch: Sequence[ScreenItem]
    ) -> dict[str, ScreeningDecision]:
        output = await self.agents["screen"](
            ScreenInput(brief=brief, stage=stage, items=tuple(batch))
        )
        assert isinstance(output, ScreenOutput)  # noqa: S101
        check_coverage([item.paper.key for item in batch], output.judgements)
        by_key = {item.paper.key: item.paper for item in batch}
        return {
            judgement.key: judge(
                judgement,
                by_key[judgement.key],
                brief,
                stage=stage,
                extra_generic_subjects=self.screening.extra_generic_subjects,
            )
            for judgement in output.judgements
        }

    async def _screen_abstract(self, state: RunState, update: Update) -> Update:
        items = [ScreenItem(paper=p) for p in state.papers if p.key not in state.decisions]
        await self._screen(state, update, items, "abstract", self.screening.abstract_batch_size)
        return update

    async def _retrieve(self, state: RunState, update: Update) -> Update:
        """Full text for the best papers left to judge, then for those accepted earlier.

        At this point a ``no_pdf`` or ``accepted`` paper comes from an earlier run. New papers go
        first at the same score. Texts saved by earlier runs are not fetched again; the others
        are saved as soon as they are here.
        """
        to_judge = _to_judge(state)
        accepted = state.papers_with("accepted")
        saved = await self._saved_texts([*to_judge, *accepted])
        waiting = [p for p in to_judge if p.key not in state.full_text_tried or p.key in saved]
        judged_first = sorted(
            waiting, key=lambda p: (-state.decisions[p.key].relevance, p.key in state.earlier)
        )[: self.screening.max_full_text]
        to_fetch = [p for p in judged_first if p.key not in saved]
        # An accepted paper only needs its text for the extraction, so it takes the room left.
        room = self.screening.max_full_text - len(judged_first)
        to_fetch += [p for p in accepted if p.key not in saved][:room]
        used = {p.key for p in (*judged_first, *accepted)}
        documents = [document for key, document in saved.items() if key in used]
        update["documents"] = tuple(documents)
        update["saved_texts"] = frozenset(d.paper_key for d in documents)
        if not to_fetch:
            return update
        output = await self.agents["retrieve"](RetrieveInput(papers=tuple(to_fetch)))
        assert isinstance(output, RetrieveOutput)  # noqa: S101
        fetched = [d for d in output.documents if d.text is not None]
        without_text = {p.key for p in to_fetch} - {d.paper_key for d in fetched}
        notes = (*output.notes, *await self._save_texts(to_fetch, fetched))
        return update | {
            "documents": (*documents, *fetched),
            "retrieve_notes": notes,
            "full_text_tried": state.full_text_tried | without_text,
        }

    async def _saved_texts(self, papers: Sequence[Paper]) -> dict[str, Document]:
        if self.memory is None:
            return {}
        return await asyncio.to_thread(self.memory.texts, papers)

    async def _save_texts(
        self, papers: Sequence[Paper], documents: Sequence[Document]
    ) -> tuple[str, ...]:
        """Save new texts for later runs. A failure is a note: this run still has its texts."""
        if self.memory is None:
            return ()
        try:
            await asyncio.to_thread(self.memory.save_texts, papers, documents)
        except RegistryError as error:
            return (f"the full texts were not saved for later runs: {error}",)
        return ()

    async def _index(self, state: RunState, update: Update) -> Update:
        """Index the new texts, and pick what the full-text pass reads of each paper to judge.

        If the passages cannot be searched, the run goes on: the pass then reads the beginning
        and the end of each text.
        """
        with_text = {d.paper_key for d in state.documents if d.status == "full_text"}
        if self.excerpts is None or not with_text:
            return update
        papers = [p for p in _to_judge(state) if p.key in with_text]
        try:
            return {"excerpts": await asyncio.to_thread(self.excerpts.make, state.brief, papers)}
        except (RegistryError, RetrievalError) as error:
            return {"index_notes": (f"screened on the start and end of each text: {error}",)}

    async def _screen_full(self, state: RunState, update: Update) -> Update:
        texts = {d.paper_key: d.text for d in state.documents}
        items = [
            ScreenItem(paper=p, text=state.excerpts.get(p.key) or texts[p.key])
            for p in _to_judge(state)
            if p.key in texts
        ]
        decisions = await self._screen(state, update, items, "full", self.screening.full_batch_size)
        for key, decision in decisions.items():
            decisions[key] = finalize(decision, has_text=key in texts)
        return update

    async def _extract(self, state: RunState, update: Update) -> Update:
        included = state.papers_with("accepted", "no_pdf")
        retrieved = {d.paper_key: d for d in state.documents}
        documents = tuple(
            retrieved.get(p.key) or _abstract_document(p)
            for p in included
            if p.key in retrieved or p.abstract
        )
        update["documents"] = documents
        output = await self.agents["extract"](
            ExtractInput(brief=state.brief, papers=tuple(included), documents=documents)
        )
        assert isinstance(output, ExtractOutput)  # noqa: S101
        return update | {"evidence": output.evidence}

    async def _synthesize(self, state: RunState, update: Update) -> Update:
        data = SynthesizeInput(
            brief=state.brief,
            papers=tuple(state.papers_with("accepted", "no_pdf")),
            evidence=state.evidence,
        )
        output = await self.agents["synthesize"](data)
        assert isinstance(output, SynthesizeOutput)  # noqa: S101
        return {"report": output.report}

    async def _verify(self, state: RunState, update: Update) -> Update:
        assert state.report is not None  # noqa: S101 - synthesize always sets it
        data = VerifyInput(report=state.report, evidence=state.evidence, documents=state.documents)
        output = await self.agents["verify"](data)
        assert isinstance(output, VerifyOutput)  # noqa: S101
        return {"report": output.report}


def _to_judge(state: RunState) -> list[Paper]:
    """The papers left for the full-text pass."""
    return state.papers_with("shortlisted", "no_pdf")


def _abstract_document(paper: Paper) -> Document:
    """A paper whose text was not retrieved (``no_pdf``) is extracted from its abstract."""
    return Document(
        paper_key=paper.key, status="abstract_only", text=paper.abstract, route="abstract"
    )
