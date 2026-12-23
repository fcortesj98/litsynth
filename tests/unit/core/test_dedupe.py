from typing import Any

import pytest

from litsynth.core.dedupe import deduplicate, is_title_match, merge_papers
from litsynth.core.models import Author, Paper, PaperIds

TITLE = "Attention Is All You Need"


def paper(title: str = TITLE, *, author: str | None = "Ashish Vaswani", **fields: Any) -> Paper:
    ids = PaperIds.model_validate(fields.pop("ids", {}))
    authors = (Author(name=author),) if author else ()
    return Paper(title=title, ids=ids, authors=authors, **fields)


# --- Identifier matching --------------------------------------------------------------------


def test_papers_sharing_a_doi_are_merged() -> None:
    a = paper(ids={"doi": "10.1000/a"}, sources=frozenset({"openalex"}))
    b = paper("Different title", ids={"doi": "https://doi.org/10.1000/A"}, sources={"crossref"})
    [merged] = deduplicate([a, b])
    assert merged.sources == {"openalex", "crossref"}


def test_identifier_chains_are_followed() -> None:
    a = paper("One", ids={"doi": "10.1000/a"})
    b = paper("Two", ids={"doi": "10.1000/a", "s2": "b" * 40})
    c = paper("Three", ids={"s2": "b" * 40, "pmid": "7"})
    [merged] = deduplicate([c, a, b])
    assert merged.ids == PaperIds(doi="10.1000/a", s2="b" * 40, pmid="7")


def test_distinct_papers_are_kept_in_input_order() -> None:
    papers = [paper("First", ids={"doi": "10.1000/1"}), paper("Second", ids={"doi": "10.1000/2"})]
    assert deduplicate(papers) == papers


def test_empty_input() -> None:
    assert deduplicate([]) == []


# --- Title matching -------------------------------------------------------------------------


def test_preprint_and_published_version_are_merged() -> None:
    preprint = paper(
        ids={"doi": "10.48550/arXiv.1706.03762"},
        year=2017,
        venue="arXiv",
        abstract="Short.",
        citation_count=10,
        sources=frozenset({"arxiv"}),
    )
    published = paper(
        "Attention is all you need.",
        ids={"doi": "10.5555/3295222.3295349"},
        year=2018,
        venue="NeurIPS",
        is_peer_reviewed=True,
        citation_count=5,
        sources=frozenset({"crossref"}),
    )
    [merged] = deduplicate([preprint, published])
    assert merged.ids == PaperIds(doi="10.5555/3295222.3295349", arxiv="1706.03762")
    assert merged.venue == "NeurIPS"
    assert merged.year == 2018
    assert merged.title == "Attention is all you need."
    assert merged.abstract == "Short."
    assert merged.citation_count == 10
    assert merged.is_peer_reviewed is True
    assert merged.sources == {"arxiv", "crossref"}


def test_same_title_with_different_dois_is_not_merged() -> None:
    papers = [paper(ids={"doi": "10.1000/a"}), paper(ids={"doi": "10.1000/b"})]
    assert len(deduplicate(papers)) == 2


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({"year": 2017}, {"year": 2019}),
        ({"author": "Ashish Vaswani"}, {"author": "Someone Else"}),
    ],
)
def test_title_match_guards(first: dict[str, Any], second: dict[str, Any]) -> None:
    assert len(deduplicate([paper(**first), paper(**second)])) == 2


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({"year": 2017}, {"year": None}),
        ({"author": "Ashish Vaswani"}, {"author": None}),
        ({"author": "Ashish Vaswani"}, {"author": "Vaswani, A."}),
    ],
)
def test_title_match_tolerates_missing_or_reordered_metadata(
    first: dict[str, Any], second: dict[str, Any]
) -> None:
    assert len(deduplicate([paper(**first), paper(**second)])) == 1


SSRN = {"doi": "10.2139/ssrn.1", "openalex": "W1", "s2": "a" * 40}
PUBLISHED = {"doi": "10.1000/a", "openalex": "W2", "s2": "b" * 40}


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("preprint", [SSRN, {"arxiv": "2401.01234", "openalex": "W1"}])
def test_a_preprint_with_its_own_ids_joins_the_published_paper(
    preprint: dict[str, str], swap: bool
) -> None:
    papers = [paper(ids=preprint, year=2023), paper(ids=PUBLISHED, year=2024)]
    [merged] = deduplicate(reversed(papers) if swap else papers)
    assert merged.ids.doi == "10.1000/a"
    assert (merged.ids.openalex, merged.year) == ("W2", 2024)


def test_two_versions_of_a_preprint_are_merged() -> None:
    versions = [paper(ids={"doi": f"10.20944/preprints1.v{n}"}) for n in (1, 2)]
    assert len(deduplicate(versions)) == 1


def test_different_preprints_with_the_same_title_stay_separate() -> None:
    assert len(deduplicate([paper(ids={"arxiv": f"2401.0000{n}"}) for n in (1, 2)])) == 2


@pytest.mark.parametrize(
    ("first", "second", "same"),
    [
        ("Zhi-Song Liu", "Liu Zhi-Song", True),
        ("MS Duarte", "Duarte M Salomé", True),
        ("Hao Sun", "Sun H", True),
        ("Sun, Hao", "H. Sun", True),
        ("Ana de la Cruz", "de la Cruz A.-B.", True),
        ("?", "Hao Sun", True),  # unknown
        ("Sun H", "H Smith", False),
        ("Wei Li", "Wei Wu", False),
    ],
)
def test_author_name_forms(first: str, second: str, same: bool) -> None:
    assert is_title_match(paper(author=first), paper(author=second)) is same
    assert is_title_match(paper(author=second), paper(author=first)) is same


# --- Links and web pages --------------------------------------------------------------------

LINK = "https://www.example.org/articles/1"
WEB = {"publication_type": "web_page", "author": None, "sources": {"web"}}


@pytest.mark.parametrize("swap", [False, True])
def test_a_web_result_joins_the_paper_with_the_same_link(swap: bool) -> None:
    found = paper(ids={"doi": "10.1000/a"}, url=LINK, year=2020, abstract="Short.")
    web = paper("Attention Is ...", url=LINK + "/", year=2026, abstract="Menu. Login. " * 9, **WEB)
    [merged] = deduplicate([web, found] if swap else [found, web])
    assert (merged.title, merged.year, merged.abstract) == (TITLE, 2020, "Short.")
    assert merged.publication_type is None  # a paper, not a web page
    assert merged.sources == {"web"}


def test_a_web_result_fills_in_a_missing_abstract() -> None:
    papers = [
        paper(ids={"doi": "10.1000/a"}),
        paper(ids={"doi": "10.1000/a"}, abstract="A.", **WEB),
    ]
    [merged] = deduplicate(papers)
    assert merged.abstract == "A."


def test_web_results_alone_stay_web_pages() -> None:
    [merged] = deduplicate([paper("One", url=LINK, **WEB), paper("Two", url=LINK, **WEB)])
    assert (merged.title, merged.publication_type) == ("One", "web_page")


def test_the_same_link_does_not_join_papers_with_different_ids() -> None:
    papers = [paper(f"Title {n}", ids={"doi": f"10.1000/{n}"}, url=LINK) for n in (1, 2)]
    assert len(deduplicate(papers)) == 2


def test_a_news_page_with_another_link_stays_separate() -> None:
    found = paper(ids={"doi": "10.1000/a"}, url=LINK)
    assert len(deduplicate([found, paper("On attention", url=LINK + "/news", **WEB)])) == 2


def test_is_title_match() -> None:
    assert is_title_match(paper(year=2017), paper("attention is all you need!", year=2018))
    assert not is_title_match(paper(), paper("Another title"))
    assert not is_title_match(paper(year=2017), paper(year=2020))
    assert not is_title_match(paper("???"), paper("???"))


def test_titles_without_words_are_never_title_matched() -> None:
    assert len(deduplicate([paper("???"), paper("!!!")])) == 2


def test_deduplicate_is_idempotent() -> None:
    papers = [
        paper(ids={"doi": "10.48550/arXiv.1706.03762"}, year=2017),
        paper(ids={"doi": "10.5555/x"}, year=2018, is_peer_reviewed=True),
        paper("Other", ids={"pmid": "1"}),
        paper("Other", ids={"pmid": "1"}, abstract="Longer abstract."),
    ]
    once = deduplicate(papers)
    assert deduplicate(once) == once
    assert len(once) == 2


# --- merge_papers ---------------------------------------------------------------------------


def test_merge_single_paper_is_identity() -> None:
    p = paper()
    assert merge_papers([p]) is p


def test_merge_requires_papers() -> None:
    with pytest.raises(ValueError, match="at least one"):
        merge_papers([])


def test_merge_resolves_conflicting_ids_by_publication_rank() -> None:
    # Records joined through a shared S2 ID but disagreeing on DOI (bad source data):
    # the peer-reviewed record's DOI wins.
    noisy = paper(ids={"s2": "c" * 40, "doi": "10.1000/wrong"})
    good = paper(ids={"s2": "c" * 40, "doi": "10.1000/right"}, is_peer_reviewed=True)
    [merged] = deduplicate([noisy, good])
    assert merged.ids.doi == "10.1000/right"


def test_merge_field_rules() -> None:
    a = paper(author=None, abstract="A longer abstract.", is_retracted=False, is_open_access=None)
    b = paper(
        ids={"doi": "10.1000/a"},
        abstract="Short.",
        url="https://example.org/a",
        is_retracted=True,
        is_open_access=False,
    )
    merged = merge_papers([a, b])
    assert merged.abstract == "A longer abstract."
    assert merged.url == "https://example.org/a"
    assert merged.authors == b.authors
    assert merged.is_retracted is True
    assert merged.is_open_access is False
    assert merged.citation_count is None


def test_merge_keeps_publication_type_of_best_record() -> None:
    preprint = Paper(ids=PaperIds(arxiv="2401.00001"), title="T", publication_type="posted-content")
    published = Paper(
        ids=PaperIds(doi="10.5555/x"),
        title="T",
        publication_type="journal-article",
        is_peer_reviewed=True,
    )
    assert merge_papers([preprint, published]).publication_type == "journal_article"
    assert merge_papers([preprint, Paper(title="T")]).publication_type == "posted_content"
