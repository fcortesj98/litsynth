"""Raw page texts, as a PDF reader gives them, to a `ParsedText`.

Lines are joined into paragraphs, words split at a line end are put back together, and page
headers, footers and page numbers are left out.
"""

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from statistics import median

from litsynth.core.models import ParsedText
from litsynth.parsing.builder import TextBuilder
from litsynth.parsing.headings import find_headings

#: Lines at the top and bottom of a page where a header or footer can be.
_EDGE_LINES = 3
#: Pages a line must be repeated on to be a header or footer.
_MIN_REPEATS = 3
_LIGATURES = str.maketrans(
    {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}
    | {"\x00": "", "\u00ad": "", "\u00a0": " "}
)
_PAGE_NUMBER = re.compile(r"(page )?\d{1,4}( (of|/) \d{1,4})?", re.IGNORECASE)
_MARKDOWN = re.compile(r"^#+( |$)")
_SPLIT_WORD = re.compile(r"[^\W\d_]-$")
_HYPHENATED = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)+")
_SENTENCE_END = re.compile(r"[.!?:][\"'\u201d\u2019)\]]?$")

Line = tuple[int, str]


def parse_pages(
    pages: Sequence[str], outline: Mapping[str, int] | None = None, *, numbered: bool = True
) -> ParsedText | None:
    """The document made of ``pages``, or ``None`` if they hold no text.

    ``numbered`` is false when the text comes as one block, without its pages.
    """
    split = [_lines(page) for page in pages]
    repeated = _repeated(split) if numbered else frozenset()
    lines: list[Line] = [
        (number, line)
        for number, page in enumerate(split, start=1)
        for position, line in enumerate(page)
        if not (numbered and _is_edge(page, position) and _is_furniture(line, repeated))
    ]
    builder = TextBuilder()
    _write(builder, lines, outline, numbered=numbered)
    if numbered:
        builder.page(len(pages))
    return builder.build()


def _lines(page: str) -> list[str]:
    lines = (" ".join(line.split()) for line in page.translate(_LIGATURES).splitlines())
    lines = (_MARKDOWN.sub("", line) for line in lines)  # "## " means a heading in tagged text
    return [line for line in lines if line]


def _is_edge(page: Sequence[str], position: int) -> bool:
    return position < _EDGE_LINES or position >= len(page) - _EDGE_LINES


def _shape(line: str) -> str:
    """``line`` with its numbers masked, so "Page 3" and "Page 4" are the same."""
    return re.sub(r"\d+", "#", line.casefold())


def _repeated(pages: Sequence[Sequence[str]]) -> frozenset[str]:
    """The shapes of the lines at the edge of several pages."""
    counts = Counter(
        shape
        for page in pages
        for shape in {_shape(line) for i, line in enumerate(page) if _is_edge(page, i)}
    )
    return frozenset(shape for shape, count in counts.items() if count >= _MIN_REPEATS)


def _is_furniture(line: str, repeated: frozenset[str]) -> bool:
    return _PAGE_NUMBER.fullmatch(line) is not None or _shape(line) in repeated


def _write(
    builder: TextBuilder,
    lines: Sequence[Line],
    outline: Mapping[str, int] | None,
    *,
    numbered: bool,
) -> None:
    texts = [text for _, text in lines]
    width = median(len(text) for text in texts) if texts else 0
    headings = find_headings(texts, outline, width)
    hyphenated = {word.casefold() for text in texts for word in _HYPHENATED.findall(text)}
    index = 0
    new_paragraph = True
    carried = ""  # first half of a word split at the end of a line
    while index < len(lines):
        page, line = lines[index]
        if numbered:
            builder.page(page)
        if (heading := headings.get(index)) and not carried:
            builder.heading(heading.title, heading.level)
            if heading.rest:
                builder.text(heading.rest)
            new_paragraph = not heading.rest
            index += heading.lines
            continue
        index += 1
        if carried:
            line, carried = _join_word(carried, line, hyphenated), ""
        if _SPLIT_WORD.search(line) and index < len(lines) and texts[index][0].islower():
            head, _, carried = line.rpartition(" ")
            line = head
        if line:
            builder.text(line, new_paragraph=new_paragraph)
            new_paragraph = False
        if not carried and _SENTENCE_END.search(line) and len(line) < 0.8 * width:
            new_paragraph = True


def _join_word(first: str, line: str, hyphenated: set[str]) -> str:
    """``first`` ("multi-") put back in front of ``line``.

    The hyphen stays only if the same word is written with it inside a line of the document.
    """
    second = re.match(r"[^\W\d_]+", line)
    word = f"{first}{second[0] if second else ''}".casefold().lstrip("([\"'\u201c")
    return first + line if word in hyphenated else first[:-1] + line
