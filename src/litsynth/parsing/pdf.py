"""Reading PDFs: the `PdfParser` interface and its pypdf implementation."""

import io
import logging
from typing import Protocol

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from litsynth.core.models import ParsedText
from litsynth.parsing.headings import title_key
from litsynth.parsing.pages import parse_pages

#: pypdf warns about every odd font or object; the text is what matters here.
logging.getLogger("pypdf").setLevel(logging.ERROR)


class UnreadablePdfError(ValueError):
    """Data that is not a PDF, or a PDF without text."""


class PdfParser(Protocol):
    """Turns a PDF into text with sections and pages. Raises `UnreadablePdfError`."""

    def parse(self, data: bytes) -> ParsedText: ...


class PypdfParser:
    """Text and outline from pypdf, sections by rules. Tables and equations are not rebuilt."""

    def parse(self, data: bytes) -> ParsedText:
        if not data.startswith(b"%PDF"):
            raise UnreadablePdfError("the response is not a PDF")
        try:
            reader = PdfReader(io.BytesIO(data))
            pages = [page.extract_text() for page in reader.pages]
        except (PyPdfError, ValueError) as error:
            raise UnreadablePdfError(f"the PDF could not be read ({error})") from error
        parsed = parse_pages(pages, _outline(reader))
        if parsed is None:
            raise UnreadablePdfError("the PDF holds no text")
        return parsed


def _outline(reader: PdfReader) -> dict[str, int]:
    """Level of each outline title, by `title_key`. A broken outline counts as none.

    If everything is under one entry, usually the paper's own title, levels start below it.
    """
    levels: dict[str, int] = {}

    def walk(items: object, level: int) -> None:
        if isinstance(items, list):
            for item in items:
                walk(item, level + 1)
        elif key := title_key(str(getattr(items, "title", ""))):
            levels.setdefault(key, level)

    try:
        walk(reader.outline, 0)
    except Exception:  # pypdf raises many types on damaged outlines, which are optional
        return {}
    if len(levels) > 1 and sum(level == 1 for level in levels.values()) == 1:
        return {key: max(level - 1, 1) for key, level in levels.items()}
    return levels
