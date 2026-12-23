from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError

from litsynth.core.errors import IdentifierConflictError
from litsynth.core.models import (
    Author,
    Claim,
    Document,
    Evidence,
    Paper,
    PaperIds,
    ParsedText,
    Report,
    ReportSection,
    ResearchBrief,
    Section,
    SourceLocation,
)

# --- PaperIds -------------------------------------------------------------------------------


def test_paper_ids_normalize_on_construction() -> None:
    ids = PaperIds(
        doi="https://doi.org/10.1000/ABC",
        arxiv="arXiv:2401.01234v2",
        openalex="https://openalex.org/w1",
        pmid="PMID: 42",
        pmcid="pmc7",
    )
    assert ids.doi == "10.1000/abc"
    assert ids.arxiv == "2401.01234"
    assert ids.openalex == "W1"
    assert ids.pmid == "42"
    assert ids.pmcid == "PMC7"


def test_paper_ids_blank_strings_become_none() -> None:
    assert PaperIds(doi="  ", arxiv="").model_dump() == PaperIds().model_dump()


def test_paper_ids_reject_invalid_identifier() -> None:
    with pytest.raises(ValidationError, match="invalid doi identifier"):
        PaperIds(doi="not-a-doi")


def test_paper_ids_reject_non_string_identifier() -> None:
    with pytest.raises(ValidationError):
        PaperIds.model_validate({"pmid": 42})


def test_paper_ids_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        PaperIds.model_validate({"isbn": "123"})


def test_arxiv_doi_moves_to_arxiv() -> None:
    ids = PaperIds(doi="10.48550/arXiv.2401.01234")
    assert ids.doi is None
    assert ids.arxiv == "2401.01234"


def test_arxiv_doi_does_not_override_existing_arxiv() -> None:
    ids = PaperIds(doi="10.48550/arXiv.2401.01234", arxiv="2402.00001")
    assert ids.doi is None
    assert ids.arxiv == "2402.00001"


def test_paper_ids_items_in_priority_order() -> None:
    ids = PaperIds(pmid="1", doi="10.1000/a", openalex="W2")
    assert list(ids.items()) == [("doi", "10.1000/a"), ("openalex", "W2"), ("pmid", "1")]


def test_paper_ids_merged_is_union() -> None:
    merged = PaperIds(doi="10.1000/a").merged(PaperIds(arxiv="2401.01234", doi="10.1000/A"))
    assert merged == PaperIds(doi="10.1000/a", arxiv="2401.01234")


def test_paper_ids_merged_raises_on_conflict() -> None:
    left, right = PaperIds(doi="10.1000/a"), PaperIds(doi="10.1000/b")
    assert left.conflicts_with(right)
    with pytest.raises(IdentifierConflictError) as info:
        left.merged(right)
    assert info.value.id_type == "doi"


def test_paper_ids_without_shared_types_do_not_conflict() -> None:
    assert not PaperIds(doi="10.1000/a").conflicts_with(PaperIds(arxiv="2401.01234"))


# --- Paper ----------------------------------------------------------------------------------


def test_paper_key_uses_highest_priority_identifier() -> None:
    paper = Paper(title="T", ids=PaperIds(openalex="W1", arxiv="2401.01234"))
    assert paper.key == "arxiv:2401.01234"


def test_paper_key_falls_back_to_title_and_year() -> None:
    a = Paper(title="A Study of Things", year=2021)
    b = Paper(title="a study  of things!", year=2021)
    c = Paper(title="A Study of Things")
    assert a.key == b.key
    assert a.key.startswith("title:")
    assert a.key.endswith("|2021")
    assert c.key.endswith("|")


def test_paper_is_immutable() -> None:
    paper = Paper(title="T")
    with pytest.raises(ValidationError):
        paper.title = "U"  # type: ignore[misc]


@pytest.mark.parametrize(
    "fields",
    [{"title": ""}, {"title": "T", "year": 99}, {"title": "T", "citation_count": -1}],
)
def test_paper_rejects_invalid_values(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Paper.model_validate(fields)


def test_author_orcid_is_normalized() -> None:
    assert Author(name="Ada", orcid="https://orcid.org/0000-0002-1694-233x").orcid == (
        "0000-0002-1694-233X"
    )
    assert Author(name="Ada", orcid="").orcid is None


def test_paper_json_round_trip() -> None:
    paper = Paper(
        ids=PaperIds(doi="10.1000/a", s2="a" * 40),
        title="Title",
        authors=(Author(name="Ada Lovelace"),),
        year=2020,
        venue="Journal",
        abstract="Abstract.",
        is_peer_reviewed=True,
        citation_count=3,
        sources=frozenset({"openalex", "s2"}),
    )
    assert Paper.model_validate_json(paper.model_dump_json()) == paper


# --- Evidence and reports -------------------------------------------------------------------


def test_source_location_rejects_inverted_span() -> None:
    with pytest.raises(ValidationError, match="char_end"):
        SourceLocation(quote="q", char_start=10, char_end=5)
    assert SourceLocation(quote="q", char_start=5, char_end=5).char_end == 5


def test_evidence_requires_full_text_status() -> None:
    with pytest.raises(ValidationError):
        Evidence.model_validate({"paper_key": "doi:10.1000/a"})
    evidence = Evidence(paper_key="doi:10.1000/a", full_text_status="abstract_only")
    assert evidence.locations == ()


def test_claim_requires_a_citation() -> None:
    with pytest.raises(ValidationError):
        Claim(text="Water is wet.", paper_keys=())
    assert Claim(text="Water is wet.", paper_keys=("doi:10.1000/a",)).verification == "unverified"


def test_report_cited_paper_keys_are_deduplicated_in_order() -> None:
    report = Report(
        question="Q?",
        sections=(
            ReportSection(
                heading="One",
                claims=(
                    Claim(text="a", paper_keys=("k2", "k1")),
                    Claim(text="b", paper_keys=("k1",)),
                ),
            ),
            ReportSection(heading="Two", claims=(Claim(text="c", paper_keys=("k3", "k2")),)),
        ),
    )
    assert report.cited_paper_keys == ("k2", "k1", "k3")


def test_report_generated_at_is_timezone_aware() -> None:
    assert Report(question="Q?").generated_at.tzinfo is not None
    with pytest.raises(ValidationError):
        Report(question="Q?", generated_at=datetime(2026, 1, 1))


def test_report_json_round_trip() -> None:
    report = Report(
        question="Q?",
        generated_at=datetime(2026, 1, 1, tzinfo=UTC),
        sections=(ReportSection(heading="H", claims=(Claim(text="c", paper_keys=("k",)),)),),
    )
    assert Report.model_validate_json(report.model_dump_json()) == report


# --- ResearchBrief and Document -------------------------------------------------------------


def test_brief_topic_defaults_to_question() -> None:
    assert ResearchBrief(question="What is RAG?").topic == "What is RAG?"
    assert ResearchBrief(question="What is RAG?", subject="rag").topic == "rag"


def test_brief_since_is_a_date() -> None:
    assert ResearchBrief(question="q", since="2020-01-01").since == date(2020, 1, 1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("status", "text", "valid"),
    [
        ("full_text", "body", True),
        ("abstract_only", "abstract", True),
        ("unavailable", None, True),
        ("full_text", None, False),
        ("unavailable", "body", False),
    ],
)
def test_document_text_matches_status(status: str, text: str | None, valid: bool) -> None:
    data = {"paper_key": "doi:10.5555/a", "status": status, "text": text}
    if valid:
        assert Document.model_validate(data).status == status
    else:
        with pytest.raises(ValidationError, match="text must be set"):
            Document.model_validate(data)


@pytest.mark.parametrize(
    ("sections", "page_starts", "message"),
    [
        ([("Data", 0, 6), ("Wind", 5, 10)], [], "must not overlap"),
        ([("Data", 0, 2)], [], "must not overlap"),
        ([("Wind", 0, 6)], [], "not at its position"),
        ([("Data", 0, 40)], [], "outside the text"),
        ([], [0, 40], "outside the text"),
        ([], [3, 0], "in order"),
    ],
)
def test_positions_must_match_the_text(
    sections: list[tuple[str, int, int]], page_starts: list[int], message: str
) -> None:
    parts = tuple(Section(title=t, start=start, end=end) for t, start, end in sections)
    with pytest.raises(ValidationError, match=message):
        ParsedText(text="Data\n\nWind", sections=parts, page_starts=tuple(page_starts))
    with pytest.raises(ValidationError, match=message):
        Document(
            paper_key="k",
            status="full_text",
            text="Data\n\nWind",
            sections=parts,
            page_starts=tuple(page_starts),
        )


def test_a_document_without_text_has_no_sections() -> None:
    with pytest.raises(ValueError, match="without text"):
        _ = Document(paper_key="k", status="unavailable").parsed
    with pytest.raises(ValidationError, match="without text"):
        Document(paper_key="k", status="unavailable", page_starts=(0,))


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        ("journal-article", "journal_article"),
        (" Expression of Concern ", "expression_of_concern"),
        ("--", None),
        (None, None),
    ],
)
def test_publication_type_is_normalized(raw: str | None, normalized: str | None) -> None:
    assert Paper(title="t", publication_type=raw).publication_type == normalized
