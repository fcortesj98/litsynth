"""Tagged text: Markdown headings (``## Methods``) and page lines (``--- Page 3 ---``).

It is how structure travels through a tool result, which is a plain string. The servers used
for PubMed Central already answer with Markdown headings, and litsynth's own server writes this
format with `render`.
"""

import re

from litsynth.core.models import ParsedText
from litsynth.parsing.builder import TextBuilder
from litsynth.parsing.pages import parse_pages

_HEADING = re.compile(r"(#{1,6})\s+(\S.*)")
_PAGE = re.compile(r"-{3} Page (\d{1,4}) -{3}")


def render(parsed: ParsedText) -> str:
    """``parsed`` as tagged text; `parse_text` gives it back if it has at least one title."""
    tags = [(s.start, 1, "#" * min(s.level, 6) + " ") for s in parsed.sections if s.title]
    for number, start in enumerate(parsed.page_starts, start=1):
        # A page that starts inside a paragraph has a space before it, not a blank line.
        inside = start > 0 and parsed.text[start - 1] == " "
        tags.append((start, 0, f"\n--- Page {number} ---\n" + ("" if inside else "\n")))
    parts: list[str] = []
    position = 0
    for start, _, tag in sorted(tags, key=lambda t: t[:2]):  # pages in order, before a heading
        parts += [parsed.text[position:start].rstrip(" "), tag]
        position = start
    return "".join([*parts, parsed.text[position:]]).strip()


def parse_text(text: str) -> ParsedText | None:
    """The text of a full-text route, tagged or plain; ``None`` if it is empty.

    A text without headings is read as raw pages, where they are found by their wording. So is
    one without pages and with a single heading, which is a server's label for the whole text.
    """
    lines = text.splitlines()
    headings = sum(_HEADING.fullmatch(line.strip()) is not None for line in lines)
    if headings > 1 or (headings and any(_PAGE.fullmatch(line.strip()) for line in lines)):
        return _parse_tagged(lines)
    pages: list[list[str]] = [[]]
    numbered = False
    for line in lines:
        if match := _PAGE.fullmatch(line.strip()):
            # Text before the first page line is the server's own and stays on page 1.
            pages += [[] for _ in range(int(match[1]) - len(pages))]
            numbered = True
        else:
            pages[-1].append(line)
    return parse_pages(["\n".join(page) for page in pages], numbered=numbered)


def _parse_tagged(lines: list[str]) -> ParsedText | None:
    builder = TextBuilder()
    new_paragraph = True
    for raw in lines:
        line = " ".join(raw.split())
        if not line:
            new_paragraph = True
        elif match := _PAGE.fullmatch(line):
            builder.page(int(match[1]))
        elif match := _HEADING.fullmatch(line):
            builder.heading(match[2], len(match[1]))
            new_paragraph = True
        else:
            builder.text(line, new_paragraph=new_paragraph)
            new_paragraph = False
    return builder.build()
