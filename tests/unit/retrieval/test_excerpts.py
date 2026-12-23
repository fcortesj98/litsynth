from collections.abc import Iterator
from pathlib import Path

import pytest

from litsynth.core.models import Paper, PaperIds, ParsedText, ResearchBrief
from litsynth.parsing import parse_text
from litsynth.retrieval.config import RetrievalConfig
from litsynth.retrieval.excerpts import (
    CONCLUSION_CHARS,
    INTRODUCTION_CHARS,
    ExcerptMaker,
    brief_query,
    write_excerpt,
)
from litsynth.retrieval.index import PassageIndex, open_index
from litsynth.screening.models import MAX_EXCERPT_CHARS
from litsynth.storage.registry import PaperRegistry, StoredText
from litsynth.testing.embedder import FakeEmbedder


def sentences(word: str, chars: int) -> str:
    """About ``chars`` characters of sentences made of ``word``."""
    sentence = f"The {word} is here. "
    return (sentence * (chars // len(sentence) + 1)).strip()


def article(**bodies: str) -> ParsedText:
    return parse_text("\n\n".join(f"## {t.replace('_', ' ')}\n\n{b}" for t, b in bodies.items()))


LONG = article(
    Abstract=sentences("abstract", 500),
    Introduction=sentences("introduction", 6_000),
    Methods=sentences("method", 6_000) + " Pumps are cooled. " + sentences("method", 3_000),
    Results=sentences("result", 9_000),
    Conclusion=sentences("conclusion", 4_000),
    References=sentences("reference", 9_000),
)


def span(parsed: ParsedText, words: str) -> tuple[int, int]:
    start = parsed.text.index(words)
    return start, start + len(words)


def test_a_text_that_fits_is_given_whole_without_references() -> None:
    parsed = article(Introduction="We ask.", Results="It works.", References="[1] Someone.")
    assert write_excerpt(parsed, []) == "## Introduction\nWe ask.\n## Results\nIt works.\n[...]"
    assert write_excerpt(ParsedText(text="No sections."), []) == "No sections."
    nested = parse_text("## Methods\n\n### Data\n\nTen people.")
    assert write_excerpt(nested, []) == "## Methods\n## Data\nTen people."


def test_introduction_conclusion_and_passages_in_the_order_of_the_text() -> None:
    excerpt = write_excerpt(LONG, [span(LONG, "Pumps are cooled.")])
    blocks = excerpt.split("\n")
    assert [b for b in blocks if b.startswith(("##", "[")) or "Pumps" in b] == [
        "[...]",  # the abstract is given to the model separately
        "## Introduction",
        "[...]",
        "## Methods",
        "Pumps are cooled.",
        "[...]",
        "## Conclusion",
        "[...]",
    ]
    introduction, conclusion = blocks[2], blocks[8]
    assert INTRODUCTION_CHARS - 100 < len(introduction) <= INTRODUCTION_CHARS
    assert CONCLUSION_CHARS - 100 < len(conclusion) <= CONCLUSION_CHARS
    assert introduction.endswith("here.")
    assert "reference" not in excerpt


def test_the_best_passages_that_fit_are_added() -> None:
    start = LONG.text.index("The result")
    spans = [(start + i * 3_000, start + i * 3_000 + 2_900) for i in range(3)]
    excerpt = write_excerpt(LONG, spans)
    assert len(excerpt) <= MAX_EXCERPT_CHARS
    assert excerpt.count("The result is") >= 2 * 2_800 // 20
    # The third one is too long, but a later short one still fits.
    pumps = span(LONG, "Pumps are cooled.")
    assert "Pumps" in write_excerpt(LONG, [*spans, pumps])


def test_overlapping_passages_are_not_repeated() -> None:
    start, _ = span(LONG, "Pumps are cooled.")
    excerpt = write_excerpt(LONG, [(start - 200, start + 17), (start, start + 300)])
    assert excerpt.count("Pumps are cooled.") == 1
    # A passage from the introduction that is already there adds nothing.
    at = LONG.text.index("The introduction")
    assert write_excerpt(LONG, [(at, at + 500)]) == write_excerpt(LONG, [])


def test_without_usual_sections_the_beginning_and_end_are_used() -> None:
    parsed = ParsedText(text=f"First words. {sentences('middle', 20_000)} Last words.")
    excerpt = write_excerpt(parsed, [])
    assert excerpt.startswith("First words.")
    assert excerpt.endswith("Last words.")
    assert "\n[...]\n" in excerpt
    assert len(excerpt) < INTRODUCTION_CHARS + CONCLUSION_CHARS + 20


def test_a_short_introduction_leaves_room_for_passages() -> None:
    parsed = article(
        Introduction="We ask.", Methods=sentences("method", 20_000), Conclusion="It works."
    )
    assert write_excerpt(parsed, []).startswith("## Introduction\nWe ask.\n[...]")
    start = parsed.text.index("The method")
    assert len(write_excerpt(parsed, [(start, start + 11_000)])) > 11_000


def test_a_long_stretch_without_sentences_is_cut() -> None:
    excerpt = write_excerpt(ParsedText(text="x" * 20_000), [])
    assert len(excerpt) == INTRODUCTION_CHARS + CONCLUSION_CHARS + len("\n[...]\n")


@pytest.mark.parametrize(
    ("brief", "query"),
    [
        (ResearchBrief(question="How?"), "How?"),
        (ResearchBrief(question="How?", subject="pumps", domain="water"), "How? pumps water"),
    ],
)
def test_the_query_comes_from_the_brief(brief: ResearchBrief, query: str) -> None:
    assert brief_query(brief) == query


@pytest.fixture
def registry() -> Iterator[PaperRegistry]:
    with PaperRegistry() as registry:
        yield registry


def test_each_paper_is_searched_for_the_brief(registry: PaperRegistry, tmp_path: Path) -> None:
    saved = Paper(title="On pumps", ids=PaperIds(doi="10.5555/a"))
    other = Paper(title="Also cooled pumps", ids=PaperIds(doi="10.5555/b"))
    unsaved = Paper(title="No text", ids=PaperIds(doi="10.5555/c"))
    results = registry.record([saved, other, unsaved], registry.start_run("q"))
    registry.save_texts(
        {r.paper_id: StoredText(LONG, "arxiv") for r in results if r.paper != unsaved}
    )
    opened: list[PassageIndex] = []

    def open_it() -> PassageIndex:
        config = RetrievalConfig()
        opened.append(open_index(registry, tmp_path / "p", FakeEmbedder(), config))
        return opened[-1]

    maker = ExcerptMaker(registry, open_it)
    assert opened == []
    never_seen = Paper(title="Never seen")
    brief = ResearchBrief(question="How are pumps cooled?")
    excerpts = maker.make(brief, [saved, unsaved, never_seen])
    assert list(excerpts) == [saved.key]
    assert "Pumps are cooled." in excerpts[saved.key]
    assert opened[0].sync() == 0  # the other text was indexed too


@pytest.mark.parametrize("abstract", [None, "Known from a source."])
def test_the_abstract_is_not_shown_twice(
    registry: PaperRegistry, tmp_path: Path, abstract: str | None
) -> None:
    paper = Paper(title="On pumps", abstract=abstract)
    plain = Paper(title="Without sections", abstract=abstract)
    results = registry.record([paper, plain], registry.start_run("q"))
    whole = ParsedText(text=f"{sentences('x', 9_000)} {sentences('abstract', 400)} " + "y " * 5_000)
    texts = (LONG, whole)
    registry.save_texts(
        {r.paper_id: StoredText(t, "arxiv") for r, t in zip(results, texts, strict=True)}
    )
    maker = ExcerptMaker(
        registry, lambda: open_index(registry, tmp_path / "p", FakeEmbedder(), RetrievalConfig())
    )
    excerpts = maker.make(ResearchBrief(question="abstract"), [paper, plain])
    assert ("The abstract is here." in excerpts[paper.key]) == (abstract is None)
    assert "The abstract is here." in excerpts[plain.key]  # nothing says where it ends
