from collections.abc import Sequence

import pytest

from litsynth.core.models import ParsedText
from litsynth.parsing import parse_text
from litsynth.retrieval.passages import Passage, split_passages


def words(texts: Sequence[str]) -> list[int]:
    return [len(text.split()) for text in texts]


def split(text: str | ParsedText, max_tokens: int = 10, overlap_tokens: int = 0) -> list[Passage]:
    parsed = parse_text(text) if isinstance(text, str) else text
    return split_passages(parsed, words, max_tokens=max_tokens, overlap_tokens=overlap_tokens)


def texts(passages: list[Passage]) -> list[str]:
    return [p.text for p in passages]


def test_passages_stay_within_a_section_and_know_where_they_are() -> None:
    parsed = parse_text(
        "--- Page 1 ---\n\n## Methods\n\nWe asked people.\n\n### Data\n\nTen people answered.\n\n"
        "--- Page 2 ---\n\n## Results\n\nIt works.\n\n## References\n\n[1] Someone. A paper."
    )
    passages = split(parsed, max_tokens=50)
    assert [(p.section, p.kind, p.page, p.text) for p in passages] == [
        ("Methods", "methods", 1, "We asked people."),
        ("Methods > Data", "methods", 1, "Ten people answered."),
        ("Results", "results", 2, "It works."),
    ]
    assert all(parsed.text[p.start : p.end] == p.text for p in passages)


def test_a_text_without_sections_is_split_too() -> None:
    [passage] = split(ParsedText(text="Only one line."))
    assert (passage.section, passage.kind, passage.page) == (None, "other", None)


def test_sentences_are_joined_up_to_the_limit() -> None:
    text = "One two three four. Five six seven eight. Nine ten eleven twelve."
    assert texts(split(text)) == [
        "One two three four. Five six seven eight.",
        "Nine ten eleven twelve.",
    ]


def test_neighbours_repeat_whole_sentences() -> None:
    text = "A one two. B three four. C five six. D seven eight. E nine ten."
    assert texts(split(text, max_tokens=9, overlap_tokens=3)) == [
        "A one two. B three four. C five six.",
        "C five six. D seven eight. E nine ten.",
    ]


def test_an_overlap_never_pushes_out_the_next_sentence() -> None:
    # The second sentence fills a passage by itself, so nothing is repeated before it.
    text = "Short one here. B two three four five six seven eight nine. End."
    assert texts(split(text, max_tokens=9, overlap_tokens=5)) == [
        "Short one here.",
        "B two three four five six seven eight nine.",
        "End.",
    ]


@pytest.mark.parametrize(
    "sentence",
    [
        "Smith et al. Showed this.",
        "See Fig. 2 for more.",
        "Models, e.g. GPT, do it.",
        "By J. Doe and others.",
    ],
)
def test_abbreviations_do_not_end_a_sentence(sentence: str) -> None:
    assert texts(split(f"{sentence} Next one.", max_tokens=6)) == [sentence, "Next one."]


def test_a_stretch_without_sentences_is_cut_between_words() -> None:
    table = " ".join(str(n) for n in range(35))
    passages = split(table)
    assert " ".join(texts(passages)) == table
    assert max(words(texts(passages))) <= 10


def test_one_endless_word_is_cut() -> None:
    def characters(texts: Sequence[str]) -> list[int]:
        return [len(text) for text in texts]

    parsed = ParsedText(text="x" * 25 + " y")
    passages = split_passages(parsed, characters, max_tokens=10, overlap_tokens=0)
    assert "".join(texts(passages)).replace(" ", "") == "x" * 25 + "y"
    assert max(len(p.text) for p in passages) <= 10


def test_a_section_with_only_a_title_has_no_passage() -> None:
    assert texts(split("## Methods\n\n### Data\n\nTen people.")) == ["Ten people."]


@pytest.mark.parametrize("overlap", [-1, 10])
def test_the_overlap_must_be_smaller_than_a_passage(overlap: int) -> None:
    with pytest.raises(ValueError, match="overlap_tokens"):
        split("Text.", overlap_tokens=overlap)
