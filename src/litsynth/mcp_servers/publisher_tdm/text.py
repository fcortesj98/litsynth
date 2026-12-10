"""Plain text from the formats publishers return: PDF, JATS XML and Elsevier full-text XML.

Deliberately simple (body paragraphs and section titles, no references, figures or tables);
better parsing can replace these functions later without changing the server.
"""

import io
import xml.etree.ElementTree as ET
from collections.abc import Iterator

from pypdf import PdfReader
from pypdf.errors import PdfReadError

#: Elements whose text is kept, one paragraph each (JATS and Elsevier names).
_TEXT_TAGS = frozenset({"title", "p", "section-title", "para", "simple-para"})
#: Elements left out with everything inside them.
_SKIP_TAGS = frozenset(
    {"ref-list", "fig", "table-wrap", "table", "float-anchor", "bibliography", "display"}
)


class UnreadableTextError(ValueError):
    """A response that is not in the expected format or holds no text."""


def pdf_to_text(data: bytes) -> str:
    """The text of every page of a PDF, pages separated by blank lines."""
    if not data.startswith(b"%PDF"):
        raise UnreadableTextError("the response is not a PDF")
    try:
        pages = [page.extract_text() for page in PdfReader(io.BytesIO(data)).pages]
    except (PdfReadError, ValueError) as error:
        raise UnreadableTextError(f"the PDF could not be read ({error})") from error
    return _non_empty("\n\n".join(text.strip() for text in pages if text.strip()))


def jats_to_text(xml: bytes | str) -> str:
    """Section titles and paragraphs of the JATS ``<body>``; the first article if several."""
    body = _first(_parse(xml), "body")
    if body is None:
        raise UnreadableTextError("no article body in the JATS response")
    return _non_empty("\n\n".join(_paragraphs(body)))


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
        return _non_empty("\n\n".join(_paragraphs(sections)))
    raw = _first(original, "rawtext")
    return _non_empty(" ".join(((raw.text if raw is not None else None) or "").split()))


def _parse(xml: bytes | str) -> ET.Element:
    try:
        return ET.fromstring(xml)  # noqa: S314 - expat resolves no external entities
    except ET.ParseError as error:
        raise UnreadableTextError(f"invalid XML ({error})") from error


def _local(tag: object) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _first(root: ET.Element, name: str) -> ET.Element | None:
    return next((el for el in root.iter() if _local(el.tag) == name), None)


def _paragraphs(element: ET.Element) -> Iterator[str]:
    for child in element:
        name = _local(child.tag)
        if name in _SKIP_TAGS:
            continue
        if name in _TEXT_TAGS:
            text = " ".join("".join(child.itertext()).split())
            if text:
                yield text
        else:
            yield from _paragraphs(child)


def _non_empty(text: str) -> str:
    if not text.strip():
        raise UnreadableTextError("the response holds no text")
    return text
