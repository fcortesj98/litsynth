"""The screening prompt, built from ``docs/screening-method.md``.

The system prompt is the same for every batch and both passes, so providers cache it. The user
message holds the brief, the pass and the documents. Documents are labelled ``D1``, ``D2``...
rather than by their paper keys, which a model could mangle; `parse` maps the labels back.
"""

from collections.abc import Sequence

from litsynth.agents.query_plan import brief_text
from litsynth.agents.stages import ScreenItem
from litsynth.core.models import Paper, ResearchBrief
from litsynth.screening.models import (
    MAX_EXCERPT_CHARS,
    MAX_REASON_CHARS,
    MAX_SUBJECTS,
    ScreeningStage,
)

#: Beginning kept of a text that is too long and has no excerpt; the rest is its end.
TEXT_HEAD_CHARS = 9_000
#: Longest abstract sent; abstracts are rarely longer.
MAX_ABSTRACT_CHARS = 4_000
MAX_AUTHORS = 3

SYSTEM_PROMPT = f"""\
You screen documents for a literature review. For each document, judge its relevance to the
research brief and answer with JSON only.

Score each document 0 to 5:
- 5: central contribution. The subject is the main object of the paper, with a new, central,
  foundational or contradictory result, or it is a reference survey of the domain.
- 4: notable contribution. A substantial, verifiable contribution to the subject (a method,
  benchmark, dataset or case study that moves it forward) without being its core.
- 3: relevant but marginal. Clearly within the domain but secondary for the subject: a close
  application that is not central, a limited contribution, an ancillary dataset or benchmark.
- 2: undecidable. Use 2 only if no case above or below clearly applies: the centrality of the
  subject is undecided, the paper is at the boundary of the domain, the document's status is
  doubtful, or the abstract is too short to judge.
- 0-1: reject. Outside the subject (another domain, or a mere mention without a contribution),
  non-scientific or not verifiable, or an erratum, retraction or editorial.
A title or an abstract is enough to decide. Do not judge the publication period: it is checked
separately.

Answer four conditions with "yes", "no" or "unclear":
- central_subject: the subject is a main object of the document (in the title, the abstract
  or a dedicated method or evaluation), even alongside other topics. "no" only when the subject
  is merely mentioned, e.g. in the related work or as one example among many. A document scored
  3 to 5 has a central subject.
- research_document: a research document (peer-reviewed article, preprint, proceedings,
  thesis) or a research laboratory's blog; "no" for a product page, technical documentation,
  press release or news item.
- verifiable_contribution: it brings something verifiable (a method, benchmark, dataset, case
  study or synthesis).
- domain_match: the application domain matches the brief's domain. For example, a medical
  application is off topic if the domain is industrial maintenance.
Answer "no" only when the document clearly fails the condition; use "unclear" when you cannot
tell.

type is the nature of the source, not its quality:
- paper: peer-reviewed article (journal, conference, survey)
- preprint: arXiv, HAL, bioRxiv, SSRN and similar
- thesis: PhD or master's thesis
- blog: a research laboratory's or team's blog
- other: anything else (product page, documentation, press release, news); score it 0 or 1

subjects: 1 to {MAX_SUBJECTS} short lowercase keywords naming the methods, domains or datasets the
document is about; no generic words such as "study", "method" or "approach".

reason: one factual English sentence of at most {MAX_REASON_CHARS} characters saying what links
the document to the subject, or what sets it apart.

Return exactly one decision per document, using the document's label as "key", and no other
fields:
{{"decisions": [{{"key": "D1", "type": "paper", "subjects": ["..."], "relevance": 4,
  "conditions": {{"central_subject": "yes", "research_document": "yes",
                 "verifiable_contribution": "yes", "domain_match": "yes"}},
  "reason": "..."}}]}}"""

_PASSES: dict[ScreeningStage, str] = {
    "abstract": "Pass: abstracts. Judge each document from its title, metadata and abstract.",
    "full": (
        "Pass: full text. Judge each document from its metadata, abstract and text excerpt. "
        "The excerpt holds parts of the text, such as the introduction, the conclusion and the "
        "passages closest to the brief; [...] marks what was left out. "
        "These documents scored 3 or more on their abstract: confirm or adjust the score."
    ),
}


def label(index: int) -> str:
    """The label of the ``index``-th document of a batch (0-based): ``D1``, ``D2``..."""
    return f"D{index + 1}"


def excerpt(text: str) -> str:
    """``text`` if short enough, else its beginning and end with the gap marked."""
    text = text.strip()
    if len(text) <= MAX_EXCERPT_CHARS:
        return text
    tail = MAX_EXCERPT_CHARS - TEXT_HEAD_CHARS
    omitted = len(text) - MAX_EXCERPT_CHARS
    return f"{text[:TEXT_HEAD_CHARS]}\n[... {omitted} characters omitted ...]\n{text[-tail:]}"


def _metadata(paper: Paper) -> str:
    parts = [f"Year: {paper.year}" if paper.year else "Year: unknown"]
    if paper.venue:
        parts.append(f"Venue: {paper.venue}")
    if paper.publication_type:
        parts.append(f"Type reported by the source: {paper.publication_type}")
    if paper.is_peer_reviewed is not None:
        parts.append(f"Peer reviewed: {'yes' if paper.is_peer_reviewed else 'no'}")
    return " | ".join(parts)


def document_block(index: int, item: ScreenItem) -> str:
    """One document of the batch, as the model sees it."""
    paper = item.paper
    lines = [f"[{label(index)}]", f"Title: {paper.title}", _metadata(paper)]
    if paper.authors:
        names = ", ".join(author.name for author in paper.authors[:MAX_AUTHORS])
        lines.append(f"Authors: {names}{' et al.' if len(paper.authors) > MAX_AUTHORS else ''}")
    if paper.url:
        lines.append(f"URL: {paper.url}")
    abstract = (paper.abstract or "").strip()
    lines.append(f"Abstract: {abstract[:MAX_ABSTRACT_CHARS]}" if abstract else "Abstract: none")
    if item.text:
        lines.append(f"Text excerpt:\n{excerpt(item.text)}")
    return "\n".join(lines)


def user_message(brief: ResearchBrief, stage: ScreeningStage, items: Sequence[ScreenItem]) -> str:
    """The brief, the pass, and every document of the batch."""
    documents = "\n\n".join(document_block(i, item) for i, item in enumerate(items))
    labels = ", ".join(label(i) for i in range(len(items)))
    return (
        f"{brief_text(brief)}\n\n{_PASSES[stage]}\n\n"
        f"Documents ({len(items)}: {labels}):\n\n{documents}"
    )
