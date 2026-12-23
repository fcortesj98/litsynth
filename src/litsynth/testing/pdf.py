"""Small synthetic PDFs for tests, so no publisher content is ever stored."""

import io
from collections.abc import Sequence

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, IndirectObject, NameObject


def make_pdf(pages: Sequence[Sequence[str]], outline: Sequence[tuple[str, int]] = ()) -> bytes:
    """A PDF with the given lines on each page, and an outline of (title, level) entries."""
    writer = PdfWriter()
    for lines in pages:
        page = writer.add_blank_page(612, 792)
        names = {"/Type": "/Font", "/Subtype": "/Type1", "/BaseFont": "/Helvetica"}
        font = DictionaryObject({NameObject(k): NameObject(v) for k, v in names.items()})
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        shown = " T* ".join(f"({line}) Tj" for line in lines)
        stream.set_data(f"BT /F1 12 Tf 14 TL 72 720 Td {shown} ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    parents: list[IndirectObject] = []
    for title, level in outline:
        parent = parents[level - 2] if level > 1 else None
        item = writer.add_outline_item(title=title, page_number=0, parent=parent)
        parents[level - 1 :] = [item]
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()
