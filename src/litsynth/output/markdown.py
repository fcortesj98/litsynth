"""Render a run as a Markdown report: the papers kept (new ones first, then those of earlier
runs), claims with numbered citations, the papers left for human review, and a reference list.
Minimal on purpose; Phase 12 adds the full exporters.
"""

from collections import Counter

from litsynth.core.models import Paper
from litsynth.graph.state import RunState

_VERIFICATION_LABELS = {
    "supported": "supported",
    "partially_supported": "partially supported",
    "unsupported": "unsupported",
    "unverified": "unverified",
}


def _escape(text: str) -> str:
    """Neutralize characters that would turn plain text into Markdown structure."""
    return text.replace("\\", "\\\\").replace("[", r"\[").replace("]", r"\]").replace("*", r"\*")


def _link(paper: Paper) -> str | None:
    if paper.ids.doi:
        return f"https://doi.org/{paper.ids.doi}"
    if paper.ids.arxiv:
        return f"https://arxiv.org/abs/{paper.ids.arxiv}"
    return paper.url


def format_reference(paper: Paper) -> str:
    """``Authors (year). Title. Venue. link`` with only the parts that are known."""
    names = [a.name for a in paper.authors]
    authors = ", ".join(names[:3]) + (" et al." if len(names) > 3 else "")
    parts = [f"{authors} ({paper.year or 'n.d.'})." if authors else f"({paper.year or 'n.d.'})."]
    parts.append(_escape(paper.title.rstrip(".")) + ".")
    if paper.venue:
        parts.append(f"*{_escape(paper.venue)}*.")
    link = _link(paper)
    if link:
        parts.append(f"<{link}>")
    return " ".join(parts)


def render_markdown(state: RunState) -> str:
    """The run's report as Markdown, ending with a newline."""
    papers = {p.key: p for p in state.papers}
    report = state.report
    lines = [f"# {_escape(state.brief.question)}", ""]
    if report is not None:
        lines += [f"_Generated {report.generated_at:%Y-%m-%d %H:%M} UTC by litsynth._", ""]
    if state.stopped is not None:
        lines += [
            f"> **The run stopped early** at `{state.stopped.node}`: {state.stopped.message}",
            "> The results below are partial.",
            "",
        ]

    lines += _kept_section(state)

    numbers: dict[str, int] = {}
    if report is None or not report.sections:
        lines += ["No findings: no paper was included.", ""] if report else []
    else:
        numbers = {key: i for i, key in enumerate(report.cited_paper_keys, start=1)}
        for section in report.sections:
            lines += [f"## {_escape(section.heading)}", ""]
            for claim in section.claims:
                cites = "".join(f"[{numbers[k]}]" for k in claim.paper_keys)
                label = _VERIFICATION_LABELS[claim.verification]
                lines.append(f"- {_escape(claim.text)} {cites} _({label})_")
            lines.append("")

    review = state.papers_with("ambiguous")
    if review:
        lines += ["## Papers for human review", ""]
        for heading, group in _new_and_earlier(state, review):
            lines += [f"### {heading}", ""] if state.earlier else []
            lines += [
                f"- {format_reference(p)} — {_escape(state.decisions[p.key].reason)}" for p in group
            ]
            lines.append("")

    if numbers:
        lines += ["## References", ""]
        for key, number in numbers.items():
            paper = papers.get(key)
            lines.append(f"{number}. {format_reference(paper) if paper else f'`{key}`'}")
        lines.append("")

    lines += _search_section(state)
    return "\n".join(lines).rstrip("\n") + "\n"


def _new_and_earlier(state: RunState, papers: list[Paper]) -> list[tuple[str, list[Paper]]]:
    """``papers`` as the groups that aren't empty: new in this run, then from earlier runs."""
    groups = [
        ("New in this run", [p for p in papers if p.key not in state.earlier]),
        ("From earlier runs", [p for p in papers if p.key in state.earlier]),
    ]
    return [(heading, group) for heading, group in groups if group]


def _kept_section(state: RunState) -> list[str]:
    """The papers kept, highest score first; one list on the first run for a brief."""
    kept = sorted(
        state.papers_with("accepted", "no_pdf"), key=lambda p: -state.decisions[p.key].relevance
    )
    lines: list[str] = []
    for heading, group in _new_and_earlier(state, kept):
        lines += [f"## {heading if state.earlier else 'Papers kept'} ({len(group)})", ""]
        for paper in group:
            decision = state.decisions[paper.key]
            lines.append(
                f"- **{decision.relevance}/5** {format_reference(paper)} — "
                f"{_escape(decision.reason)}"
            )
        lines.append("")
    if state.earlier and kept and all(p.key in state.earlier for p in kept):
        lines = ["No new paper was kept in this run.", "", *lines]
    return lines


def _search_section(state: RunState) -> list[str]:
    """How the candidates were found: the queries and the sources that returned them."""
    if not state.search_queries:
        return []
    lines = ["## Search", "", "Queries:", ""]
    lines += [f"- {_escape(query)}" for query in state.search_queries]
    counts = Counter(name for paper in state.candidates for name in paper.sources)
    if counts:
        found = ", ".join(f"{name} ({n})" for name, n in sorted(counts.items()))
        lines += ["", f"Candidates by source: {found}."]
    since = state.brief.since
    lines += ["", f"Published since {since:%Y-%m-%d}." if since else "No date limit."]
    return [*lines, ""]
