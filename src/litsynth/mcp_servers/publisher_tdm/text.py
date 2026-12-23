"""Text from the formats publishers return: PDF, JATS XML and Elsevier full-text XML.

The answer is tagged text (`litsynth.parsing.render`): section titles as Markdown headings, and
page lines for PDFs. Body paragraphs and section titles are kept; figures and tables are not,
nor are the references of XML articles.
"""

import xml.etree.ElementTree as ET

from litsynth.parsing import PypdfParser, UnreadablePdfError, render
from litsynth.parsing.builder import TextBuilder

#: Elements whose text is kept, one paragraph each (JATS and Elsevier names).
_TEXT_TAGS = frozenset({"title", "p", "section-title", "para", "simple-para"})
#: Section titles, when they are directly inside a section.
_TITLE_TAGS = frozenset({"title", "section-title"})
_SECTION_TAGS = frozenset({"sec", "section"})
#: Elements left out with everything inside them.
_SKIP_TAGS = frozenset(
    {"ref-list", "fig", "table-wrap", "table", "float-anchor", "bibliography", "display"}
)


class UnreadableTextError(ValueError):
    """A response that is not in the expected format or holds no text."""


def pdf_to_text(data: bytes) -> str:
    """The text of a PDF, with its sections and pages."""
    try:
        return render(PypdfParser().parse(data))
    except UnreadablePdfError as error:
        raise UnreadableTextError(str(error)) from error


def jats_to_text(xml: bytes | str) -> str:
    """Sections and paragraphs of the JATS ``<body>``; the first article if several."""
    body = _first(_parse(xml), "body")
    if body is None:
        raise UnreadableTextError("no article body in the JATS response")
    return _sections_text(body)


def elsevier_to_text(xml: bytes | str) -> str:
    """The body of an Elsevier full-text response (``originalText``).

    Elsevier returns only metadata and the abstract for articles the caller is not entitled
    to; that case is reported as such rather than returned as text.
    """
    original = _first(_parse(xml), "originalText")
    if original is None:
        raise UnreadableTextError("abstract only: not entitled to the full text of this article")
    sections = _first(original, "sections")
    if sections is not None:
        return _sections_text(sections)
    raw = _first(original, "rawtext")
    text = " ".join(((raw.text if raw is not None else None) or "").split())
    if not text:
        raise UnreadableTextError("the response holds no text")
    return text


def _parse(xml: bytes | str) -> ET.Element:
    try:
        return ET.fromstring(xml)  # noqa: S314 - expat resolves no external entities
    except ET.ParseError as error:
        raise UnreadableTextError(f"invalid XML ({error})") from error


def _local(tag: object) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _first(root: ET.Element, name: str) -> ET.Element | None:
    return next((el for el in root.iter() if _local(el.tag) == name), None)


def _sections_text(element: ET.Element) -> str:
    builder = TextBuilder()
    _add(builder, element, 0)
    parsed = builder.build()
    if parsed is None:
        raise UnreadableTextError("the response holds no text")
    return render(parsed)


def _add(builder: TextBuilder, element: ET.Element, level: int) -> None:
    """The sections and paragraphs inside ``element``, a section of depth ``level``."""
    in_section = _local(element.tag) in _SECTION_TAGS
    for child in element:
        name = _local(child.tag)
        if name in _SKIP_TAGS:
            continue
        if name in _TEXT_TAGS:
            text = " ".join("".join(child.itertext()).split())
            if text and in_section and name in _TITLE_TAGS:
                builder.heading(text, level)
            elif text:
                builder.text(text)
        else:
            _add(builder, child, level + (name in _SECTION_TAGS))
