"""The part of a full text that is worth reading to judge a paper for a brief (ADR 0014).

An excerpt holds the beginning of the introduction, the beginning of the conclusion, and the
passages closest to the brief, in the order of the text. Plain Python on top of the passage
search; no LLM.
"""

from collections.abc import Callable, Iterable, Sequence

from litsynth.core.models import Paper, ParsedText, ResearchBrief, Section
from litsynth.retrieval.index import PassageIndex
from litsynth.screening.models import MAX_EXCERPT_CHARS
from litsynth.storage.passages import PassageFilter
from litsynth.storage.registry import PaperRegistry

INTRODUCTION_CHARS = 3_000
CONCLUSION_CHARS = 2_000
#: Passages asked for per paper. Some repeat the introduction or conclusion, or do not fit.
MAX_PASSAGES = 15
GAP = "[...]"

Span = tuple[int, int]


class ExcerptMaker:
    """Indexes the saved texts, and writes the excerpt of each paper for a brief.

    The index is opened when it is first needed, because its libraries take seconds to load.
    """

    def __init__(self, registry: PaperRegistry, open_index: Callable[[], PassageIndex]) -> None:
        self._registry = registry
        self._open_index = open_index

    def make(self, brief: ResearchBrief, papers: Iterable[Paper]) -> dict[str, str]:
        """Excerpts by paper key. A paper whose text is not saved is left out."""
        index = self._open_index()
        index.sync()
        listed = list(papers)
        found = {
            paper.key: (match[0], bool(paper.abstract))
            for paper, match in zip(listed, self._registry.match(listed), strict=True)
            if match is not None
        }
        texts = self._registry.texts(paper_id for paper_id, _ in found.values())
        query = brief_query(brief)
        excerpts: dict[str, str] = {}
        for key, (paper_id, has_abstract) in found.items():
            if paper_id not in texts:
                continue
            parsed = texts[paper_id].parsed
            only = PassageFilter(paper_ids=[paper_id])
            hits = index.search(query, limit=MAX_PASSAGES, only=only)
            # The model gets the abstract with the metadata, so it is not shown twice.
            front = _front(parsed) if has_abstract else 0
            spans = [
                (hit.passage.start, hit.passage.end) for hit in hits if hit.passage.start >= front
            ]
            excerpts[key] = write_excerpt(parsed, spans)
        return excerpts


def brief_query(brief: ResearchBrief) -> str:
    """What to look for in a text: the question, with the subject and domain if they are set."""
    return " ".join(part for part in (brief.question, brief.subject, brief.domain) if part)


def write_excerpt(
    parsed: ParsedText, closest: Sequence[Span], *, max_chars: int = MAX_EXCERPT_CHARS
) -> str:
    """At most ``max_chars`` of ``parsed``, with section titles, and gaps marked.

    ``closest`` are the passages to add after the introduction and conclusion, best first. A text
    that fits is given whole. References and acknowledgements are always left out.
    """
    content = [(s.start, s.end) for s in parsed.content] or [(0, len(parsed.text))]
    whole = _render(parsed, content)
    if len(whole) <= max_chars:
        return whole
    first, last = content[0][0], content[-1][1]
    introduction = _run_of(parsed.sections, "introduction") or (first, last)
    conclusion = _run_of(reversed(parsed.sections), "conclusion")
    chosen = [_start_of(parsed.text, introduction, INTRODUCTION_CHARS)]
    if conclusion is not None:
        chosen.append(_start_of(parsed.text, conclusion, CONCLUSION_CHARS))
    else:
        chosen.append((max(first, last - CONCLUSION_CHARS), last))
    for span in closest:
        if len(_render(parsed, [*chosen, span])) <= max_chars:
            chosen.append(span)
    return _render(parsed, chosen)


def _front(parsed: ParsedText) -> int:
    """Where the title page and abstract end: the start of the first other section."""
    if len(parsed.sections) < 2:
        return 0
    return next((s.start for s in parsed.sections if s.title and s.kind != "abstract"), 0)


def _run_of(sections: Iterable[Section], kind: str) -> Span | None:
    """The first neighbouring sections of ``kind``, in the order given, as one span."""
    run: list[Section] = []
    for section in sections:
        if section.kind == kind:
            run.append(section)
        elif run:
            break
    return (min(s.start for s in run), max(s.end for s in run)) if run else None


def _start_of(text: str, span: Span, max_chars: int) -> Span:
    """The beginning of ``span``, up to the end of a sentence if there is one."""
    start, end = span
    if end - start <= max_chars:
        return span
    cut = text.rfind(". ", start, start + max_chars)
    return start, cut + 1 if cut > start else start + max_chars


def _render(parsed: ParsedText, spans: Iterable[Span]) -> str:
    """The spans in order, joined where they touch, each part of a section under its title."""
    merged: list[Span] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    blocks: list[str] = []
    title: str | None = None
    position = 0
    for start, end in merged:
        if parsed.text[position:start].strip():
            blocks.append(GAP)
        position = end
        for section in parsed.sections or (Section(start=0, end=len(parsed.text)),):
            low, high = max(start, section.start), min(end, section.end)
            if low >= high:
                continue
            body = parsed.text[max(low, section.start + len(section.title or "")) : high].strip()
            if section.title and section.title != title:
                blocks.append(f"## {section.title}")
                title = section.title
            if body:
                blocks.append(body)
    if parsed.text[position:].strip():
        blocks.append(GAP)
    return "\n".join(blocks)
