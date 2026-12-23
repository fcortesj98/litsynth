"""The pypdf parser on synthetic PDFs."""

import pytest
from pypdf import PdfReader

from litsynth.parsing import PypdfParser, UnreadablePdfError
from litsynth.testing.pdf import make_pdf

LINE = "Words of an ordinary line that fills the whole width of the column"


def test_sections_and_pages_from_numbers() -> None:
    parsed = PypdfParser().parse(make_pdf([["1 Introduction", LINE], ["2 Methods", LINE]]))
    assert [(s.title, parsed.page_at(s.start)) for s in parsed.sections] == [
        ("1 Introduction", 1),
        ("2 Methods", 2),
    ]


def test_outline_gives_titles_and_levels() -> None:
    pages = [["Wind farms", LINE, "Blade wear", LINE]]
    outline = [("Wind farms", 1), ("Blade wear", 2), ("Not in the text", 1), ("...", 1)]
    parsed = PypdfParser().parse(make_pdf(pages, outline))
    assert [(s.title, s.level) for s in parsed.sections] == [("Wind farms", 1), ("Blade wear", 2)]


def test_outline_under_the_title_of_the_paper() -> None:
    pages = [["My paper", "Wind farms", LINE, "Blade wear", LINE]]
    outline = [("My paper", 1), ("Wind farms", 2), ("Blade wear", 3)]
    parsed = PypdfParser().parse(make_pdf(pages, outline))
    assert [s.level for s in parsed.sections] == [1, 1, 2]


def test_a_broken_outline_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(self: PdfReader) -> object:
        raise KeyError("/First")

    monkeypatch.setattr(PdfReader, "outline", property(broken))
    parsed = PypdfParser().parse(make_pdf([["1 Introduction", LINE]], [("1 Introduction", 1)]))
    assert [s.title for s in parsed.sections] == ["1 Introduction"]


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"<html>login</html>", "not a PDF"),
        (b"%PDF-1.7 truncated", "could not be read"),
        (make_pdf([[""]]), "holds no text"),
    ],
)
def test_unreadable_pdfs(data: bytes, message: str) -> None:
    with pytest.raises(UnreadablePdfError, match=message):
        PypdfParser().parse(data)
