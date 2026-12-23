from datetime import UTC, date, datetime
from typing import Any

from litsynth.core.models import (
    Author,
    Claim,
    Paper,
    PaperIds,
    Report,
    ReportSection,
    ResearchBrief,
)
from litsynth.graph.state import RunState, StopReason
from litsynth.output.markdown import format_reference, render_markdown
from litsynth.screening.models import ScreeningDecision

BRIEF = ResearchBrief(question="What is [RAG]?")
A = Paper(
    ids=PaperIds(doi="10.5555/a"),
    title="Paper *A*.",
    authors=(Author(name="Ann One"),),
    year=2023,
    venue="Venue",
)
B = Paper(ids=PaperIds(arxiv="2401.00001"), title="Paper B", year=2024)
C = Paper(title="Paper C", url="https://example.org/c")


def decision(key: str, status: str, reason: str = "Reason.") -> ScreeningDecision:
    return ScreeningDecision.model_validate(
        {
            "key": key,
            "relevance": 2,
            "reason": reason,
            "status": status,
            "stage": "abstract",
            "decided_by": "model",
        }
    )


def state(**fields: Any) -> RunState:
    return RunState(**({"brief": BRIEF, "papers": (A, B, C)} | fields))


REPORT = Report(
    question=BRIEF.question,
    generated_at=datetime(2026, 1, 2, 3, 4, tzinfo=UTC),
    sections=(
        ReportSection(
            heading="Findings",
            claims=(
                Claim(text="A and B agree.", paper_keys=(A.key, B.key), verification="supported"),
                Claim(text="Only B.", paper_keys=(B.key,)),
            ),
        ),
    ),
)


def test_full_report() -> None:
    text = render_markdown(state(report=REPORT, decisions={C.key: decision(C.key, "ambiguous")}))
    assert text == (
        "# What is \\[RAG\\]?\n"
        "\n"
        "_Generated 2026-01-02 03:04 UTC by litsynth._\n"
        "\n"
        "## Findings\n"
        "\n"
        "- A and B agree. [1][2] _(supported)_\n"
        "- Only B. [2] _(unverified)_\n"
        "\n"
        "## Papers for human review\n"
        "\n"
        "- (n.d.). Paper C. <https://example.org/c> \u2014 Reason.\n"
        "\n"
        "## References\n"
        "\n"
        "1. Ann One (2023). Paper \\*A\\*. *Venue*. <https://doi.org/10.5555/a>\n"
        "2. (2024). Paper B. <https://arxiv.org/abs/2401.00001>\n"
    )


def test_run_stopped_before_synthesis() -> None:
    stopped = StopReason(node="screen_abstract", message="Per-run cost cap reached.")
    text = render_markdown(state(stopped=stopped))
    assert "> **The run stopped early** at `screen_abstract`: Per-run cost cap reached." in text
    assert "_Generated" not in text
    assert "## References" not in text


def test_report_without_findings() -> None:
    text = render_markdown(state(report=REPORT.model_copy(update={"sections": ()})))
    assert "No findings: no paper was included." in text
    assert "## References" not in text


def test_cited_key_without_paper_and_other_statuses() -> None:
    report = REPORT.model_copy(
        update={
            "sections": (ReportSection(heading="H", claims=(Claim(text="t", paper_keys=("x",)),)),)
        }
    )
    text = render_markdown(state(report=report, decisions={A.key: decision(A.key, "rejected")}))
    assert "1. `x`" in text
    assert "human review" not in text


def test_reference_author_list_is_shortened() -> None:
    paper = Paper(title="T", authors=tuple(Author(name=n) for n in "ABCD"))
    assert format_reference(paper) == "A, B, C et al. (n.d.). T."


def test_search_section_lists_queries_and_sources() -> None:
    found = (
        A.model_copy(update={"sources": frozenset({"openalex", "crossref"})}),
        B.model_copy(update={"sources": frozenset({"arxiv"})}),
        C.model_copy(update={"sources": frozenset({"openalex"})}),
    )
    brief = BRIEF.model_copy(update={"since": date(2023, 1, 1)})
    text = render_markdown(
        state(brief=brief, candidates=found, search_queries=("rag *maintenance*", "llm"))
    )
    assert text.endswith(
        "## Search\n\nQueries:\n\n- rag \\*maintenance\\*\n- llm\n\n"
        "Candidates by source: arxiv (1), crossref (1), openalex (2).\n\n"
        "Published since 2023-01-01.\n"
    )


def test_search_section_without_candidates_or_date() -> None:
    text = render_markdown(state(search_queries=("q",)))
    assert text.endswith("## Search\n\nQueries:\n\n- q\n\nNo date limit.\n")
    assert "## Search" not in render_markdown(state())


def test_kept_papers_are_one_list_on_a_first_run() -> None:
    best = decision(B.key, "accepted", "Has [it].").model_copy(update={"relevance": 5})
    text = render_markdown(state(decisions={A.key: decision(A.key, "no_pdf"), B.key: best}))
    assert (
        "## Papers kept (2)\n"
        "\n"
        "- **5/5** (2024). Paper B. <https://arxiv.org/abs/2401.00001> \u2014 Has \\[it\\].\n"
        "- **2/5** Ann One (2023). Paper \\*A\\*. *Venue*. <https://doi.org/10.5555/a>"
        " \u2014 Reason.\n"
    ) in text
    assert "earlier runs" not in text


def test_new_papers_come_before_those_of_earlier_runs() -> None:
    decisions = {
        A.key: decision(A.key, "accepted"),
        B.key: decision(B.key, "no_pdf"),
        C.key: decision(C.key, "ambiguous"),
    }
    text = render_markdown(state(decisions=decisions, earlier=frozenset({A.key, C.key})))
    order = [
        "## New in this run (1)",
        "Paper B",
        "## From earlier runs (1)",
        "Ann One",
        "## Papers for human review\n\n### From earlier runs",
        "Paper C",
    ]
    positions = [text.index(part) for part in order]
    assert positions == sorted(positions)
    assert "### New in this run" not in text


def test_a_run_without_new_papers_says_so() -> None:
    known = state(decisions={A.key: decision(A.key, "accepted")}, earlier=frozenset({A.key}))
    assert "No new paper was kept in this run.\n\n## From earlier runs (1)" in render_markdown(
        known
    )
