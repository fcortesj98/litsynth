"""Raw pages to text: paragraphs, split words, page headers, sections and exact positions."""

from litsynth.core.models import ParsedText
from litsynth.parsing import parse_pages

LINE = "Words of an ordinary line that fills the whole width of the column"


def parsed(*pages: str, numbered: bool = True) -> ParsedText:
    result = parse_pages(pages, numbered=numbered)
    assert result is not None
    return result


def test_lines_become_paragraphs() -> None:
    text = f"{LINE}\n{LINE}\nand its end.\n\n  {LINE}  \nlast words"
    assert parsed(text).text == f"{LINE} {LINE} and its end.\n\n{LINE} last words"


def test_split_words_are_joined() -> None:
    page = (
        "A real-time model for envi-\nronmental data, with a real-\ntime core and long-\n"
        "Term tests of a data-\nset"
    )
    assert parsed(page).text == (
        "A real-time model for environmental data, with a real-time core and long- "
        "Term tests of a dataset"
    )


def test_a_line_that_is_only_half_a_word() -> None:
    assert (
        parsed("An example of envi-\nron-\nmental data").text == "An example of environmental data"
    )


def test_ligatures_and_hidden_characters() -> None:
    assert parsed("Arti\ufb01cial\u00a0e\ufb00ort\x00 with so\u00adft hyphens").text == (
        "Artificial effort with soft hyphens"
    )
    assert parsed("### Prompt\n#\ntext").text == "Prompt text"


def test_headers_footers_and_page_numbers_are_removed() -> None:
    pages = [f"Journal of Wind {n}\n{LINE} {n}\n{LINE}\n{LINE}\n{LINE}\n{n}" for n in range(1, 4)]
    pages = [p.replace(f"{LINE} {n}", f"{'abc'[n - 1]} {LINE}") for n, p in enumerate(pages, 1)]
    result = parsed(*pages)
    assert "Journal" not in result.text
    assert not any(c.isdigit() for c in result.text)
    assert [result.text[start] for start in result.page_starts] == ["a", "b", "c"]
    kept = parsed("\n".join(["12", LINE]), numbered=False)
    assert kept.text.startswith("12")


def test_sections_have_exact_positions() -> None:
    result = parsed(
        f"A title\nAbstract\n{LINE}\n1 Introduction\n{LINE}\n{LINE}",
        f"{LINE}\n2 Methods\n2.1 Turbine data\n{LINE}\nReferences\nSmith 2020",
    )
    assert [(s.title, s.kind, s.level) for s in result.sections] == [
        (None, "other", 1),
        ("Abstract", "abstract", 1),
        ("1 Introduction", "introduction", 1),
        ("2 Methods", "methods", 1),
        ("2.1 Turbine data", "methods", 2),  # takes the kind of its parent
        ("References", "references", 1),
    ]
    bodies = [result.body(s) for s in result.sections]
    assert bodies == ["A title", LINE, f"{LINE} {LINE} {LINE}", "", LINE, "Smith 2020"]
    assert [result.page_at(s.start) for s in result.sections] == [1, 1, 1, 2, 2, 2]
    assert [s.kind for s in result.content] == [s.kind for s in result.sections[:-1]]


def test_empty_pages() -> None:
    assert parse_pages([]) is None
    assert parse_pages(["", " \n "]) is None
    result = parsed("", "Second page only", "")
    assert result.page_starts == (0, 0, len(result.text))
    assert result.page_at(0) == 2


def test_run_in_abstract_keeps_its_first_words() -> None:
    result = parsed(f"Abstract: {LINE}\ngoes on")
    assert result.body(result.sections[0]) == f"{LINE} goes on"
