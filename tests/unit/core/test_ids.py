import pytest

from litsynth.core.errors import InvalidIdentifierError
from litsynth.core.ids import (
    arxiv_id_from_doi,
    arxiv_version,
    canonical_link,
    ids_from_url,
    is_preprint_doi,
    normalize_arxiv_id,
    normalize_doi,
    normalize_openalex_id,
    normalize_orcid,
    normalize_pmcid,
    normalize_pmid,
    normalize_s2_id,
    normalize_title,
    strip_site_name,
)

S2_ID = "649def34f8be52c8b66281af98ae884c09aef38b"


@pytest.mark.parametrize(
    "raw",
    [
        "10.1000/XYZ.123",
        " 10.1000/xyz.123 ",
        "doi:10.1000/xyz.123",
        "DOI: 10.1000/xyz.123",
        "https://doi.org/10.1000/xyz.123",
        "http://dx.doi.org/10.1000/XYZ.123",
        "doi.org/10.1000/xyz.123",
    ],
)
def test_normalize_doi(raw: str) -> None:
    assert normalize_doi(raw) == "10.1000/xyz.123"


def test_normalize_doi_decodes_url_escapes() -> None:
    assert normalize_doi("https://doi.org/10.1002/%28SICI%291097") == "10.1002/(sici)1097"


@pytest.mark.parametrize("raw", ["", "10.1000", "11.1000/xyz", "10.12/xyz", "not a doi"])
def test_normalize_doi_rejects_invalid(raw: str) -> None:
    with pytest.raises(InvalidIdentifierError) as info:
        normalize_doi(raw)
    assert info.value.id_type == "doi"
    assert info.value.value == raw


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2401.01234", "2401.01234"),
        ("2401.01234v3", "2401.01234"),
        ("arXiv:2401.01234v2", "2401.01234"),
        ("https://arxiv.org/abs/2401.01234v1", "2401.01234"),
        ("https://arxiv.org/pdf/2401.01234v1.pdf", "2401.01234"),
        ("http://export.arxiv.org/abs/0704.0001", "0704.0001"),
        ("hep-th/9901001", "hep-th/9901001"),
        ("HEP-TH/9901001v2", "hep-th/9901001"),
        ("math.gt/0309136", "math.GT/0309136"),
    ],
)
def test_normalize_arxiv_id(raw: str, expected: str) -> None:
    assert normalize_arxiv_id(raw) == expected


@pytest.mark.parametrize("raw", ["", "2401.123", "24010.1234", "hep-th/99", "arxiv.org/abs/"])
def test_normalize_arxiv_id_rejects_invalid(raw: str) -> None:
    with pytest.raises(InvalidIdentifierError):
        normalize_arxiv_id(raw)


@pytest.mark.parametrize(
    ("raw", "expected"), [("2401.01234v3", 3), ("2401.01234", None), ("hep-th/9901001v12", 12)]
)
def test_arxiv_version(raw: str, expected: int | None) -> None:
    assert arxiv_version(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("10.48550/arXiv.2401.01234", "2401.01234"),
        ("https://doi.org/10.48550/ARXIV.2401.01234", "2401.01234"),
        ("10.1000/xyz", None),
        ("not a doi", None),
        ("10.48550/arxiv.garbage", None),
    ],
)
def test_arxiv_id_from_doi(raw: str, expected: str | None) -> None:
    assert arxiv_id_from_doi(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "W2741809807",
        "w2741809807",
        "https://openalex.org/W2741809807",
        "https://api.openalex.org/works/W2741809807",
    ],
)
def test_normalize_openalex_id(raw: str) -> None:
    assert normalize_openalex_id(raw) == "W2741809807"


@pytest.mark.parametrize("raw", ["A123", "W", "https://openalex.org/A5023888391"])
def test_normalize_openalex_id_rejects_non_works(raw: str) -> None:
    with pytest.raises(InvalidIdentifierError):
        normalize_openalex_id(raw)


@pytest.mark.parametrize(
    "raw",
    [
        S2_ID,
        S2_ID.upper(),
        f"https://www.semanticscholar.org/paper/{S2_ID}",
        f"https://www.semanticscholar.org/paper/Some-Title-Slug/{S2_ID}",
    ],
)
def test_normalize_s2_id(raw: str) -> None:
    assert normalize_s2_id(raw) == S2_ID


def test_normalize_s2_id_rejects_invalid() -> None:
    with pytest.raises(InvalidIdentifierError):
        normalize_s2_id("1234")


@pytest.mark.parametrize(
    "raw", ["12345678", "PMID: 12345678", "012345678", "https://pubmed.ncbi.nlm.nih.gov/12345678/"]
)
def test_normalize_pmid(raw: str) -> None:
    assert normalize_pmid(raw) == "12345678"


@pytest.mark.parametrize("raw", ["0", "abc", "1234567890"])
def test_normalize_pmid_rejects_invalid(raw: str) -> None:
    with pytest.raises(InvalidIdentifierError):
        normalize_pmid(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "PMC1234567",
        "pmc1234567",
        "1234567",
        "PMCID: PMC1234567",
        "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1234567/",
    ],
)
def test_normalize_pmcid(raw: str) -> None:
    assert normalize_pmcid(raw) == "PMC1234567"


@pytest.mark.parametrize("raw", ["PMC0", "PMC", "PMCabc"])
def test_normalize_pmcid_rejects_invalid(raw: str) -> None:
    with pytest.raises(InvalidIdentifierError):
        normalize_pmcid(raw)


@pytest.mark.parametrize(
    "raw", ["0000-0002-1694-233X", "0000-0002-1694-233x", "https://orcid.org/0000-0002-1694-233X"]
)
def test_normalize_orcid(raw: str) -> None:
    assert normalize_orcid(raw) == "0000-0002-1694-233X"


def test_normalize_orcid_rejects_invalid() -> None:
    with pytest.raises(InvalidIdentifierError):
        normalize_orcid("0000-0002-1694")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Deep Learning", "deep learning"),
        ("  Deep   learning. ", "deep learning"),
        ("Deep-Learning: A <i>Survey</i>!", "deep learning a survey"),
        ("Café résumé", "cafe resume"),
        ("snake_case_title", "snake case title"),
    ],
)
def test_normalize_title(raw: str, expected: str) -> None:
    assert normalize_title(raw) == expected


# --- Links ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://doi.org/10.1000/Xyz", {"doi": "10.1000/xyz"}),
        ("https://www.example.org/doi/full/10.1000/xyz.1", {"doi": "10.1000/xyz.1"}),
        ("https://example.org/articles/10.1000/xyz.1/full", {"doi": "10.1000/xyz.1"}),
        ("https://example.org/content/pdf/10.1000/xyz.pdf", {"doi": "10.1000/xyz"}),
        (
            "https://example.org/article/10.1000/17-65/2083/3/03/pdf",
            {"doi": "10.1000/17-65/2083/3/03"},
        ),
        ("https://example.org/doi/10.1000%2Fxyz?download=true", {"doi": "10.1000/xyz"}),
        ("https://example.org/one/article?id=10.1000/xyz", {"doi": "10.1000/xyz"}),
        ("https://arxiv.org/pdf/2401.01234v2", {"arxiv": "2401.01234"}),
        ("https://arxiv.org/html/2401.01234v1", {"arxiv": "2401.01234"}),
        (f"https://www.semanticscholar.org/paper/A-title%3A-Doe/{'a' * 40}", {"s2": "a" * 40}),
        ("https://pubmed.ncbi.nlm.nih.gov/123/", {"pmid": "123"}),
        ("https://pmc.ncbi.nlm.nih.gov/articles/PMC123/pdf/x.pdf", {"pmcid": "PMC123"}),
        ("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC123", {"pmcid": "PMC123"}),
    ],
)
def test_ids_from_url(url: str, expected: dict[str, str]) -> None:
    assert ids_from_url(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "",
        "not a link",
        "http://[bad",
        "ftp://example.org/10.1000/xyz",
        "https://example.org/news/10.2024/a-story",  # October 2024, not a DOI
        "https://example.org/v10.1/xyz",
        "https://example.org/article?id=42",
        "https://academic.oup.com/j/article/doi/10.1000/abc/btx1/456",  # where the DOI ends?
        "https://arxiv.org/list/cs.AI/recent",
        "https://arxiv.org/abs/not-an-id",
        "https://www.semanticscholar.org/author/1",
        "https://pubmed.ncbi.nlm.nih.gov/?term=x",
        "https://pmc.ncbi.nlm.nih.gov/search",
    ],
)
def test_links_without_an_identifier(url: str) -> None:
    assert ids_from_url(url) == {}


def test_canonical_link() -> None:
    same = ["https://www.example.org/a/", "http://example.org/a", "https://example.org/a#top"]
    assert {canonical_link(url) for url in same} == {"example.org/a"}
    assert canonical_link("https://example.org/watch?v=1") == "example.org/watch?v=1"
    abstract = "https://www.sciencedirect.com/science/article/abs/pii/S1"
    assert canonical_link(abstract) == canonical_link(abstract.replace("/abs", ""))
    assert canonical_link("https://example.org/") is None
    assert canonical_link("no link") is None


def test_is_preprint_doi() -> None:
    assert is_preprint_doi("10.2139/ssrn.123")
    assert not is_preprint_doi("10.1000/ssrn.123")


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Frontiers | A paper", "A paper"),
        ("A paper | Semantic Scholar", "A paper"),
        ("A paper - ScienceDirect", "A paper"),
        ("(PDF) A paper", "A paper"),
        ("A paper - with a dash", "A paper - with a dash"),
        ("Frontiers of science", "Frontiers of science"),
        ("PMC", "PMC"),
    ],
)
def test_strip_site_name(title: str, expected: str) -> None:
    assert strip_site_name(title) == expected
