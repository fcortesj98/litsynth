"""Deterministic stub agents for every pipeline stage. No network, no LLM."""

from litsynth.agents.base import BaseAgent
from litsynth.agents.stages import (
    ExtractInput,
    ExtractOutput,
    RetrieveInput,
    RetrieveOutput,
    ScreenInput,
    ScreenOutput,
    SearchInput,
    SearchOutput,
    SynthesizeInput,
    SynthesizeOutput,
    VerifyInput,
    VerifyOutput,
)
from litsynth.agents.stubs.data import SAMPLE_PAPERS
from litsynth.core.models import Claim, Document, Evidence, Report, ReportSection
from litsynth.screening.models import ScreeningJudgement

_ALL_YES = dict.fromkeys(
    ("central_subject", "research_document", "verifiable_contribution", "domain_match"), "yes"
)


def _first_sentence(text: str) -> str:
    return text.split(". ")[0].rstrip(".") + "."


class StubSearch(BaseAgent[SearchInput, SearchOutput]):
    name = "stub_search"
    description = "Returns built-in fictional sample papers, whatever the brief."

    async def run(self, data: SearchInput) -> SearchOutput:
        return SearchOutput(papers=SAMPLE_PAPERS[: data.max_results])


class StubScreen(BaseAgent[ScreenInput, ScreenOutput]):
    name = "stub_screen"
    description = "Scores 3 if a paper has an abstract or text, else 2; every condition 'yes'."

    async def run(self, data: ScreenInput) -> ScreenOutput:
        judgements = []
        for item in data.items:
            paper = item.paper
            has_content = bool(item.text or paper.abstract)
            judgements.append(
                ScreeningJudgement.model_validate(
                    {
                        "key": paper.key,
                        "type": "paper" if paper.is_peer_reviewed else "preprint",
                        "subjects": [data.brief.subject] if data.brief.subject else [],
                        "relevance": 3 if has_content else 2,
                        "conditions": _ALL_YES,
                        "reason": "Stub: has an abstract or text."
                        if has_content
                        else "Stub: no abstract, so centrality cannot be judged.",
                    }
                )
            )
        return ScreenOutput(judgements=tuple(judgements))


class StubRetrieve(BaseAgent[RetrieveInput, RetrieveOutput]):
    name = "stub_retrieve"
    description = "Uses the abstract as text; closed-access papers have no text."

    async def run(self, data: RetrieveInput) -> RetrieveOutput:
        documents = [
            Document(paper_key=p.key, status="unavailable")
            if p.is_open_access is False or not p.abstract
            else Document(paper_key=p.key, status="abstract_only", text=p.abstract, route="stub")
            for p in data.papers
        ]
        return RetrieveOutput(documents=tuple(documents))


class StubExtract(BaseAgent[ExtractInput, ExtractOutput]):
    name = "stub_extract"
    description = "One evidence record per document with text, summarized by its first sentence."

    async def run(self, data: ExtractInput) -> ExtractOutput:
        evidence = [
            Evidence(
                paper_key=doc.paper_key,
                full_text_status="full_text" if doc.status == "full_text" else "abstract_only",
                summary=_first_sentence(doc.text),
            )
            for doc in data.documents
            if doc.text
        ]
        return ExtractOutput(evidence=tuple(evidence))


class StubSynthesize(BaseAgent[SynthesizeInput, SynthesizeOutput]):
    name = "stub_synthesize"
    description = "One 'Findings' section with one claim per evidence record."

    async def run(self, data: SynthesizeInput) -> SynthesizeOutput:
        claims = tuple(
            Claim(text=ev.summary or "No summary.", paper_keys=(ev.paper_key,))
            for ev in data.evidence
        )
        sections = (ReportSection(heading="Findings", claims=claims),) if claims else ()
        return SynthesizeOutput(report=Report(question=data.brief.question, sections=sections))


class StubVerify(BaseAgent[VerifyInput, VerifyOutput]):
    name = "stub_verify"
    description = "Returns the report unchanged: every claim stays 'unverified'."

    async def run(self, data: VerifyInput) -> VerifyOutput:
        return VerifyOutput(report=data.report)
