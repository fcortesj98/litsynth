"""The stubs, run stage by stage the way the graph (PR 3c) will run them."""

from datetime import date

from litsynth.agents.stages import (
    ExtractInput,
    RetrieveInput,
    ScreenInput,
    ScreenItem,
    SearchInput,
    SynthesizeInput,
    VerifyInput,
)
from litsynth.agents.stubs import (
    StubExtract,
    StubRetrieve,
    StubScreen,
    StubSearch,
    StubSynthesize,
    StubVerify,
)
from litsynth.agents.stubs.data import SAMPLE_PAPERS
from litsynth.core.dedupe import deduplicate
from litsynth.core.models import Document, Evidence, ResearchBrief
from litsynth.screening.rules import finalize, judge, prefilter
from litsynth.testing.fakes import fake_deps

BRIEF = ResearchBrief(
    question="How is RAG used for industrial maintenance?",
    subject="RAG",
    since=date(2020, 1, 1),
)


async def test_search_returns_samples_up_to_max_results() -> None:
    agent = StubSearch(fake_deps())
    assert (await agent(SearchInput(brief=BRIEF))).papers == SAMPLE_PAPERS
    assert len((await agent(SearchInput(brief=BRIEF, max_results=2))).papers) == 2


def test_samples_cover_every_skeleton_path() -> None:
    papers = deduplicate(SAMPLE_PAPERS)
    assert len(papers) == len(SAMPLE_PAPERS) - 1  # preprint merged into the published paper
    rejected = [p for p in papers if prefilter(p, BRIEF) is not None]
    assert [p.year for p in rejected] == [2005]


async def test_screen_scores_by_content() -> None:
    with_abstract, no_abstract = SAMPLE_PAPERS[0], SAMPLE_PAPERS[4]
    batch = ScreenInput(
        brief=BRIEF,
        stage="abstract",
        items=(ScreenItem(paper=with_abstract), ScreenItem(paper=no_abstract)),
    )
    output = await StubScreen(fake_deps())(batch)
    decisions = [
        judge(j, p, BRIEF, stage="abstract")
        for j, p in zip(output.judgements, (with_abstract, no_abstract), strict=True)
    ]
    assert [d.status for d in decisions] == ["shortlisted", "ambiguous"]
    assert decisions[0].subjects == ("rag",)
    assert decisions[1].type == "preprint"


async def test_screen_full_pass_uses_text_and_brief_without_subject() -> None:
    no_abstract = SAMPLE_PAPERS[4]
    batch = ScreenInput(
        brief=ResearchBrief(question="q"),
        stage="full",
        items=(ScreenItem(paper=no_abstract, text="Full text."),),
    )
    (judgement,) = (await StubScreen(fake_deps())(batch)).judgements
    assert (judgement.relevance, judgement.subjects) == (3, ())


async def test_retrieve_and_finalize() -> None:
    published, _, closed, _, no_abstract = SAMPLE_PAPERS
    output = await StubRetrieve(fake_deps())(RetrieveInput(papers=(published, closed, no_abstract)))
    assert [d.status for d in output.documents] == ["abstract_only", "unavailable", "unavailable"]
    assert output.documents[0].text == published.abstract

    rejected = prefilter(published, ResearchBrief(question="q", since=date(2030, 1, 1)))
    assert rejected is not None  # rules-decided papers are already final
    assert finalize(rejected, has_text=False) is rejected


async def test_extract_synthesize_verify() -> None:
    documents = (
        Document(paper_key="a", status="abstract_only", text="First point. Second point."),
        Document(paper_key="b", status="full_text", text="Only sentence"),
        Document(paper_key="c", status="unavailable"),
    )
    extracted = await StubExtract(fake_deps())(
        ExtractInput(brief=BRIEF, papers=SAMPLE_PAPERS, documents=documents)
    )
    assert [(e.paper_key, e.full_text_status, e.summary) for e in extracted.evidence] == [
        ("a", "abstract_only", "First point."),
        ("b", "full_text", "Only sentence."),
    ]

    synthesized = await StubSynthesize(fake_deps())(
        SynthesizeInput(brief=BRIEF, papers=SAMPLE_PAPERS, evidence=extracted.evidence)
    )
    report = synthesized.report
    assert report.question == BRIEF.question
    assert [c.text for c in report.sections[0].claims] == ["First point.", "Only sentence."]
    assert report.cited_paper_keys == ("a", "b")

    verified = await StubVerify(fake_deps())(
        VerifyInput(report=report, evidence=extracted.evidence, documents=documents)
    )
    assert verified.report == report
    assert {c.verification for s in verified.report.sections for c in s.claims} == {"unverified"}


async def test_synthesize_handles_missing_summary_and_no_evidence() -> None:
    agent = StubSynthesize(fake_deps())
    empty = await agent(SynthesizeInput(brief=BRIEF, papers=(), evidence=()))
    assert empty.report.sections == ()
    one = await agent(
        SynthesizeInput(
            brief=BRIEF,
            papers=(),
            evidence=(Evidence(paper_key="a", full_text_status="abstract_only"),),
        )
    )
    assert one.report.sections[0].claims[0].text == "No summary."
