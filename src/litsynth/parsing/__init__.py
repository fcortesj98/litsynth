"""Full texts with their structure: sections, pages and positions (`ParsedText`), no LLM.

- `parse_text`: the text a full-text route returned.
- `PdfParser`: the interface for reading a PDF; `PypdfParser` is the only implementation.
- `render`: a `ParsedText` as tagged text, which `parse_text` reads back.

See ``docs/adr/0019-structured-full-text.md``.
"""

from litsynth.parsing.pages import parse_pages
from litsynth.parsing.pdf import PdfParser, PypdfParser, UnreadablePdfError
from litsynth.parsing.tagged import parse_text, render

__all__ = [
    "PdfParser",
    "PypdfParser",
    "UnreadablePdfError",
    "parse_pages",
    "parse_text",
    "render",
]
