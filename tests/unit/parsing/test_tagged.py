"""Tagged text, the form in which sections and pages travel through a tool result."""

import json
from collections.abc import Callable

from mcp.types import CallToolResult

from litsynth.parsing import parse_pages, parse_text, render
from litsynth.sources.fulltext import result_text

LINE = "Words of an ordinary line that fills the whole width of the column"
#: Text between two titles; numbers closer than this are taken for a list.
BODY = "\n".join([LINE] * 4)


def test_round_trip() -> None:
    pages = [
        f"Title.\n1 Introduction\n{BODY}\nSome words",
        f"Then {LINE}\n1.1 Scope\n{BODY}\nThe end",
        "",
        f"2 Methods\nOther {BODY}",
        "",
    ]
    parsed = parse_pages(pages)
    assert parsed is not None
    tagged = render(parsed)
    assert tagged.splitlines()[:5] == ["--- Page 1 ---", "", "Title.", "", "# 1 Introduction"]
    assert "\n--- Page 2 ---\nThen" in tagged  # inside a paragraph: no blank line
    assert "\n## 1.1 Scope\n" in tagged
    assert parse_text(tagged) == parsed


def test_one_title_is_enough_when_there_are_pages() -> None:
    parsed = parse_pages(["Abstract\nShort end.\n\nLicense text on a line", LINE])
    assert parsed is not None
    assert parse_text(render(parsed)) == parsed


def test_markdown_from_a_server() -> None:
    parsed = parse_text("### Introduction\n\nFirst line\nsecond line\n\nNew one\n\n### Data\n\nEnd")
    assert parsed is not None
    assert parsed.text == "Introduction\n\nFirst line second line\n\nNew one\n\nData\n\nEnd"
    assert [(s.title, s.kind, s.level) for s in parsed.sections] == [
        ("Introduction", "introduction", 3),
        ("Data", "other", 3),
    ]
    assert parsed.page_starts == ()
    assert parsed.page_at(5) is None


def test_text_without_headings_is_read_as_pages() -> None:
    text = f"Title: A\n\n--- Page 1 ---\n1 Introduction\n{BODY}\n--- Page 3 ---\n2 Methods\nEnd"
    parsed = parse_text(text)
    assert parsed is not None
    assert [s.title for s in parsed.sections] == [None, "1 Introduction", "2 Methods"]
    assert [parsed.page_at(s.start) for s in parsed.sections] == [1, 1, 3]


def test_a_single_heading_is_a_label_for_the_whole_text() -> None:
    parsed = parse_text(f"### Extracted PDF Text\n\n1 Introduction\n{BODY}\n2 Methods\nEnd")
    assert parsed is not None
    assert [s.title for s in parsed.sections][1:] == ["1 Introduction", "2 Methods"]


def test_empty_text() -> None:
    assert parse_text("") is None
    assert parse_text(" \n ") is None


def test_recorded_pubmed_central_answer(fixture_text: Callable[..., str]) -> None:
    data = json.loads(fixture_text("sources", "fulltext", "get_fulltext_pmcid.json"))
    parsed = parse_text(result_text(CallToolResult.model_validate(data), "content") or "")
    assert parsed is not None
    assert parsed.sections[0].title == "Section 1"
    assert len(parsed.sections) > 1
