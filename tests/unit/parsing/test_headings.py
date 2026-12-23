"""Which lines are section titles: numbering, outlines, usual titles, lists and contents."""

import pytest

from litsynth.parsing.headings import find_headings, kind_of, strip_number, title_key

TEXT = "A full line of ordinary text that is part of a paragraph and goes on"
#: Text between two titles; numbers closer than this are taken for a list.
BODY = [TEXT] * 4


def titles(lines: list[str], outline: dict[str, int] | None = None, width: float = 60) -> list[str]:
    return [h.title for h in find_headings(lines, outline, width).values()]


@pytest.mark.parametrize(
    ("title", "kind"),
    [
        ("1 Introduction", "introduction"),
        ("2. Related Work", "background"),
        ("II. STATE OF THE ART", "background"),
        ("3 | Materials and Methods", "methods"),
        ("Proposed approach", "methods"),
        ("4.2 Experimental results", "results"),
        ("5 Results and Discussion", "results"),
        ("Discussion of case 1", "discussion"),
        ("5. General Conclusion and Outlook", "conclusion"),
        ("Acknowledgments", "acknowledgements"),
        ("CRediT authorship contribution statement", "acknowledgements"),
        ("REFERENCES", "references"),
        ("Appendix A. Notation", "appendix"),
        ("Abstract:", "abstract"),
        ("Wind turbines", "other"),
    ],
)
def test_kind_of(title: str, kind: str) -> None:
    assert kind_of(title) == kind


def test_numbers_are_split_from_titles() -> None:
    assert strip_number("2.1.3 Data") == "Data"
    assert strip_number("4 | Results") == "Results"
    assert strip_number("IX. Results") == "Results"
    assert strip_number("3D printing") == "3D printing"
    assert title_key("2.1 Deep  Learning (v2)") == title_key("DEEP LEARNING V2")


def test_numbered_titles_follow_each_other() -> None:
    lines = ["1 Introduction", *BODY, "1.1 Scope", *BODY, "2 Model", *BODY, "4 Tests", TEXT]
    found = find_headings(lines, width=60)
    assert [(i, h.title, h.level) for i, h in found.items()] == [
        (0, "1 Introduction", 1),
        (5, "1.1 Scope", 2),
        (10, "2 Model", 1),
        (15, "4 Tests", 1),  # one missed title is allowed
    ]


def test_roman_numbers() -> None:
    lines = ["I. INTRODUCTION", *BODY, "II. MODEL", *BODY, "III. TESTS", *BODY, "IV. LIMITS", TEXT]
    assert titles(lines) == ["I. INTRODUCTION", "II. MODEL", "III. TESTS", "IV. LIMITS"]


def test_a_distant_list_does_not_break_the_numbering() -> None:
    """ "2 Fast" and "3 Cheap" fit after "1", but the real sections make a longer chain."""
    lines = ["1 Introduction", *BODY, "2 Fast", *BODY, "3 Cheap", *BODY]
    lines += ["1.1 Scope", *BODY, "1.2 Aims", *BODY, "2 Model", *BODY, "3 Tests", TEXT]
    assert titles(lines) == ["1 Introduction", "1.1 Scope", "1.2 Aims", "2 Model", "3 Tests"]


def test_lists_and_sentences_are_not_titles() -> None:
    lines = [
        "1 Introduction",
        *BODY,
        "1. Read the data",
        "2. Train the model",
        "3) Test it",
        *BODY,
        "2. We present a new framework to train and to test all the models",
        "with less data.",
        "2 x = 3 y + 4 z",
        "2 Wind speeds of the month, in metres per second; see Table 4 and Figure 5",
        "9 Far from the others",
        "2 Model",
        *BODY,
    ]
    assert titles(lines) == ["1 Introduction", "2 Model"]


def test_a_number_alone_far_from_the_start_is_not_a_section() -> None:
    assert titles([*BODY, "7 Turbines", TEXT]) == []


def test_wrapped_and_run_in_titles() -> None:
    lines = [
        "1 Introduction",
        *BODY,
        "1.1 Data. We use two public sets.",
        *BODY,
        "1.2 Combining physical models with",
        "learned ones",
        *BODY,
        "2 A MODEL OF WIND",
        "TURBINES",
        *BODY,
        "2.1 A run-in title of far too many words to be one, since it goes on and on and on and "
        "on. Then text.",
    ]
    found = find_headings(lines, width=60)
    assert [(h.title, h.lines, h.rest) for h in found.values()] == [
        ("1 Introduction", 1, ""),
        ("1.1 Data.", 1, "We use two public sets."),
        ("1.2 Combining physical models with learned ones", 2, ""),
        ("2 A MODEL OF WIND TURBINES", 2, ""),
    ]


def test_usual_titles_need_no_number() -> None:
    lines = ["Abstract: We study wind.", *BODY, "Methods", *BODY, "methods", "Conclusions", TEXT]
    found = find_headings(lines, width=60)
    assert [(h.title, h.rest) for h in found.values()] == [
        ("Abstract", "We study wind."),
        ("Methods", ""),
        ("Conclusions", ""),
    ]


def test_reference_entries_are_not_titles() -> None:
    lines = ["1 Introduction", *BODY, "2 References", *BODY, "3 Smith, J. Wind", *BODY, *BODY, TEXT]
    lines += ["3 Appendix on data", TEXT]
    assert titles(lines) == ["1 Introduction", "2 References", "3 Appendix on data"]


def test_outline_titles_win_and_appear_once() -> None:
    outline = {title_key(t): level for t, level in (("Wind farms", 1), ("Blade wear and tear", 2))}
    lines = [
        "Wind farms",
        *BODY,
        "Blade wear",
        "and tear",
        *BODY,
        "Wind farms",
        "{Wind farms",
        TEXT,
    ]
    found = find_headings(lines, outline, 60)
    assert [(i, h.title, h.level, h.lines) for i, h in found.items()] == [
        (0, "Wind farms", 1, 1),
        (5, "Blade wear and tear", 2, 2),
    ]


def test_same_title_under_two_numbers_is_two_sections() -> None:
    lines = ["1 Farms", *BODY, "1.1 Data", *BODY, "2 Blades", *BODY, "2.1 Data", TEXT]
    outline = {title_key(line): 5 for line in lines if line != TEXT}
    found = find_headings(lines, outline, 60)
    assert [(h.title, h.level) for h in found.values()] == [
        ("1 Farms", 1),
        ("1.1 Data", 2),
        ("2 Blades", 1),
        ("2.1 Data", 2),
    ]


def test_table_of_contents_is_skipped() -> None:
    names = ["1 Introduction", "2 Model", "3 Data", "4 Tests", "5 Limits", "6 Conclusion"]
    dotted = [f"{name} ........ {page}" for page, name in enumerate(names, 1)]
    body = [line for name in names for line in (name, *BODY)]
    for contents in (names, dotted):
        found = find_headings([*contents, *BODY, *body], width=60)
        assert [h.title for h in found.values()] == names
        assert min(found) == len(names) + 4


def test_formulas_are_not_titles() -> None:
    assert titles(["1.1 = 2. Then text", *BODY]) == []


def test_no_lines() -> None:
    assert find_headings([]) == {}
