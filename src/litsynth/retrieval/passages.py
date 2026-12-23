"""Split a full text into passages for the search (ADR 0021).

A passage is a stretch of whole sentences from one section, given as positions in the text, so
its section and page are exact. Neighbouring passages overlap a little: a sentence at the edge of
one passage is also found with what comes after it. Plain Python; the embedding model only
counts the tokens.
"""

import re
from collections.abc import Callable, Iterable, Sequence
from itertools import pairwise

from pydantic import BaseModel, ConfigDict, Field

from litsynth.core.models import ParsedText, Section, SectionKind

#: Tokens in each of several texts.
TokenCounter = Callable[[Sequence[str]], Sequence[int]]
Span = tuple[int, int]

_BREAK = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]*[A-Z0-9])|\n\s*\n")
#: "et al. [3]" and "Fig. 2" are not the end of a sentence.
_ABBREVIATION = re.compile(
    r"\b(?:al|figs?|eqs?|refs?|secs?|tabs?|nos?|vols?|pp?|vs|cf|ca|approx|dr|prof|e\.g|i\.e|[A-Z])\.$",
    re.IGNORECASE,
)


class Passage(BaseModel):
    """``text[start:end]`` of one paper's full text, and where that is."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    section: str | None = Field(
        default=None, description="Section title after those above it: 'Methods > Data'."
    )
    kind: SectionKind = "other"
    page: int | None = Field(default=None, ge=1, description="Page it starts on, if known.")


def split_passages(
    parsed: ParsedText, count_tokens: TokenCounter, *, max_tokens: int, overlap_tokens: int
) -> list[Passage]:
    """The passages of ``parsed`` in order, leaving out references and acknowledgements."""
    if not 0 <= overlap_tokens < max_tokens:
        raise ValueError("overlap_tokens must be at least 0 and less than max_tokens")
    paths = _section_paths(parsed.sections)
    sections = parsed.content if parsed.sections else (Section(start=0, end=len(parsed.text)),)
    passages: list[Passage] = []
    for section in sections:
        body = _trim(parsed.text, section.start + len(section.title or ""), section.end)
        pieces = _pieces(parsed.text, body, count_tokens, max_tokens)
        for start, end in _pack(pieces, max_tokens, overlap_tokens):
            passages.append(
                Passage(
                    text=parsed.text[start:end],
                    start=start,
                    end=end,
                    section=paths.get(section.start),
                    kind=section.kind,
                    page=parsed.page_at(start),
                )
            )
    return passages


def _section_paths(sections: Iterable[Section]) -> dict[int, str]:
    """The title of each section after the titles above it, by where the section starts."""
    above: list[Section] = []
    paths: dict[int, str] = {}
    for section in sections:
        above = [s for s in above if s.level < section.level]
        if section.title:
            above.append(section)
            paths[section.start] = " > ".join(s.title or "" for s in above)
    return paths


def _trim(text: str, start: int, end: int) -> Span:
    """The span without the white space at both ends."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _pieces(
    text: str, span: Span, count_tokens: TokenCounter, max_tokens: int
) -> list[tuple[Span, int]]:
    """The sentences of a span with their tokens. One that is too long is cut between words."""
    sentences = _sentences(text, span)
    counts = count_tokens([text[a:b] for a, b in sentences]) if sentences else []
    pieces: list[tuple[Span, int]] = []
    for sentence, count in zip(sentences, counts, strict=True):
        if count <= max_tokens:
            pieces.append((sentence, count))
        else:  # e.g. a table: no sentence ends
            pieces += _pieces_of_long(text, sentence, count_tokens, max_tokens)
    return pieces


def _sentences(text: str, span: Span) -> list[Span]:
    start, end = span
    cuts = [start]
    for match in _BREAK.finditer(text, start, end):
        if "\n" in match[0] or not _ABBREVIATION.search(
            text, max(start, match.start() - 8), match.start()
        ):
            cuts.append(match.end())
    cuts.append(end)
    return [s for a, b in pairwise(cuts) if (s := _trim(text, a, b))[0] < s[1]]


def _pieces_of_long(
    text: str, span: Span, count_tokens: TokenCounter, max_tokens: int
) -> list[tuple[Span, int]]:
    """Halve a span at the space nearest its middle until every part fits."""
    start, end = span
    [count] = count_tokens([text[start:end]])
    if count <= max_tokens or end - start < 2:
        return [(span, count)]
    middle = (start + end) // 2
    before, after = text.rfind(" ", start, middle), text.find(" ", middle, end)
    cut = min(
        (c for c in (before, after) if c > start), key=lambda c: abs(c - middle), default=middle
    )
    halves = (_trim(text, start, cut), _trim(text, cut, end))
    return [
        p for h in halves if h[0] < h[1] for p in _pieces_of_long(text, h, count_tokens, max_tokens)
    ]


def _pack(pieces: Sequence[tuple[Span, int]], max_tokens: int, overlap_tokens: int) -> list[Span]:
    """Join neighbouring sentences up to ``max_tokens``.

    Each passage repeats the last sentences of the one before, up to ``overlap_tokens``.
    """
    spans: list[Span] = []
    first = 0
    while first < len(pieces):
        total, last = 0, first
        while last < len(pieces) and (last == first or total + pieces[last][1] <= max_tokens):
            total += pieces[last][1]
            last += 1
        spans.append((pieces[first][0][0], pieces[last - 1][0][1]))
        if last == len(pieces):
            break
        # Step back over whole sentences, as long as the next new one still fits after them.
        following, repeated = last, 0
        while following - 1 > first:
            tokens = repeated + pieces[following - 1][1]
            if tokens > overlap_tokens or tokens + pieces[last][1] > max_tokens:
                break
            following, repeated = following - 1, tokens
        first = following
    return spans
