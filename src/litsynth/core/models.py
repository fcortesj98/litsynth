"""Domain models exchanged between agents and graph nodes.

All models are immutable and reject unknown fields. Derive changed copies with
``model_copy(update=...)``. `Evidence`, `Claim` and `Report` are intentionally minimal; later
phases add fields with defaults so existing data keeps validating.
"""

import hashlib
import re
from bisect import bisect_right
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime
from typing import Any, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from litsynth.core.errors import IdentifierConflictError
from litsynth.core.ids import (
    arxiv_id_from_doi,
    normalize_arxiv_id,
    normalize_doi,
    normalize_openalex_id,
    normalize_orcid,
    normalize_pmcid,
    normalize_pmid,
    normalize_s2_id,
    normalize_title,
)

IdType = Literal["doi", "arxiv", "openalex", "s2", "pmid", "pmcid"]

#: Order in which identifiers are preferred when choosing a paper's key.
ID_PRIORITY: tuple[IdType, ...] = ("doi", "arxiv", "openalex", "s2", "pmid", "pmcid")

_NORMALIZERS: dict[str, Callable[[str], str]] = {
    "doi": normalize_doi,
    "arxiv": normalize_arxiv_id,
    "openalex": normalize_openalex_id,
    "s2": normalize_s2_id,
    "pmid": normalize_pmid,
    "pmcid": normalize_pmcid,
}


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


# --- Papers ---------------------------------------------------------------------------------


class PaperIds(_Model):
    """Identifiers of one scholarly work, each in canonical form (see `litsynth.core.ids`).

    An arXiv DataCite DOI (``10.48550/arXiv.<id>``) is stored as ``arxiv``, not ``doi``, so a
    preprint and its published version never disagree on ``doi``.
    """

    doi: str | None = None
    arxiv: str | None = None
    openalex: str | None = None
    s2: str | None = None
    pmid: str | None = None
    pmcid: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _move_arxiv_doi(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("doi"), str):
            arxiv_id = arxiv_id_from_doi(data["doi"])
            if arxiv_id is not None:
                data = {**data, "doi": None}
                if not data.get("arxiv"):
                    data["arxiv"] = arxiv_id
        return data

    @field_validator(*ID_PRIORITY, mode="before")
    @classmethod
    def _normalize(cls, value: Any, info: ValidationInfo) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            if not value.strip():
                return None
            return _NORMALIZERS[str(info.field_name)](value)
        return value

    def items(self) -> Iterator[tuple[IdType, str]]:
        """Yield ``(id_type, value)`` for each identifier that is set, in `ID_PRIORITY` order."""
        for id_type in ID_PRIORITY:
            value: str | None = getattr(self, id_type)
            if value is not None:
                yield id_type, value

    def conflicts_with(self, other: "PaperIds") -> bool:
        """Return True if both have a value for some identifier type and the values differ."""
        return any(
            mine is not None and theirs is not None and mine != theirs
            for mine, theirs in ((getattr(self, t), getattr(other, t)) for t in ID_PRIORITY)
        )

    def merged(self, other: "PaperIds") -> "PaperIds":
        """Return the union of both identifier sets.

        Raises:
            IdentifierConflictError: if both carry different values for the same type.
        """
        data: dict[str, str | None] = {}
        for id_type in ID_PRIORITY:
            mine: str | None = getattr(self, id_type)
            theirs: str | None = getattr(other, id_type)
            if mine is not None and theirs is not None and mine != theirs:
                raise IdentifierConflictError(id_type, mine, theirs)
            data[id_type] = mine if mine is not None else theirs
        return PaperIds.model_validate(data)


#: `Paper.publication_type` of a web search result, as opposed to a record of a scholarly source.
WEB_PAGE = "web_page"


class Author(_Model):
    name: str = Field(min_length=1)
    orcid: str | None = None

    @field_validator("orcid")
    @classmethod
    def _normalize_orcid(cls, value: str | None) -> str | None:
        return normalize_orcid(value) if value else None


class Paper(_Model):
    """Metadata for one scholarly work, possibly merged from several sources."""

    ids: PaperIds = Field(default_factory=PaperIds)
    title: str = Field(min_length=1)
    authors: tuple[Author, ...] = ()
    year: int | None = Field(default=None, ge=1000, le=2100)
    venue: str | None = None
    publication_type: str | None = Field(
        default=None,
        description=(
            "Work type reported by the source (e.g. Crossref 'journal-article', OpenAlex "
            "'erratum'), normalized to lowercase snake_case."
        ),
    )
    abstract: str | None = None
    url: str | None = None
    is_peer_reviewed: bool | None = None
    is_retracted: bool | None = None
    is_open_access: bool | None = None
    citation_count: int | None = Field(default=None, ge=0)
    sources: frozenset[str] = frozenset()

    @field_validator("publication_type")
    @classmethod
    def _normalize_publication_type(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
        return normalized or None

    @property
    def key(self) -> str:
        """A key that identifies this work within a run.

        The highest-priority identifier (``doi:10.1000/xyz``), or for papers with no identifier
        a hash of the normalized title plus the year (``title:<hash>|2021``). Durable identity
        across runs is the registry's job, since a paper can gain identifiers over time.
        """
        for id_type, value in self.ids.items():
            return f"{id_type}:{value}"
        digest = hashlib.sha256(normalize_title(self.title).encode()).hexdigest()[:16]
        return f"title:{digest}|{self.year if self.year is not None else ''}"


# --- Research brief and retrieval -----------------------------------------------------------


class ResearchBrief(_Model):
    """What a run is about: the question plus the scope used to search and screen papers."""

    question: str = Field(min_length=1)
    subject: str | None = Field(
        default=None, description="Short name of the subject; defaults to the question."
    )
    domain: str | None = Field(
        default=None, description="Application domain, e.g. 'industrial maintenance'."
    )
    inclusion: tuple[str, ...] = ()
    exclusion: tuple[str, ...] = ()
    since: date | None = Field(
        default=None,
        description="Lower bound on the publication date; any paper since then is in period.",
    )

    @property
    def topic(self) -> str:
        """The subject if set, otherwise the question."""
        return self.subject or self.question


DocumentStatus = Literal["full_text", "abstract_only", "unavailable"]


SectionKind = Literal[
    "abstract",
    "introduction",
    "background",
    "methods",
    "results",
    "discussion",
    "conclusion",
    "references",
    "acknowledgements",
    "appendix",
    "other",
]


class Section(_Model):
    """One section of a text: ``text[start:end]``, which begins with its title if it has one.

    A subsection is a section of its own, right after its parent, with a higher ``level``.
    """

    title: str | None = Field(default=None, min_length=1)
    kind: SectionKind = "other"
    level: int = Field(default=1, ge=1)
    start: int = Field(ge=0)
    end: int = Field(ge=0)


class ParsedText(_Model):
    """A text with its sections and pages, both given as positions in ``text``."""

    text: str = Field(min_length=1)
    sections: tuple[Section, ...] = Field(default=(), description="In order, without gaps.")
    page_starts: tuple[int, ...] = Field(
        default=(), description="Where each page starts, from page 1; empty if not known."
    )

    @model_validator(mode="after")
    def _positions_match_text(self) -> Self:
        position = 0
        for section in self.sections:
            title = section.title or ""
            if section.start < position or section.end < section.start + len(title):
                raise ValueError("sections must be in order and must not overlap")
            if not self.text.startswith(title, section.start):
                raise ValueError(f"section title {title!r} is not at its position in the text")
            position = section.end
        if list(self.page_starts) != sorted(self.page_starts):
            raise ValueError("page_starts must be in order")
        if max(position, *self.page_starts, 0) > len(self.text):
            raise ValueError("a position is outside the text")
        return self

    def body(self, section: Section) -> str:
        """The text of ``section`` without its title."""
        return self.text[section.start + len(section.title or "") : section.end].strip()

    @property
    def content(self) -> tuple[Section, ...]:
        """The sections about the work itself: no references or acknowledgements."""
        return tuple(s for s in self.sections if s.kind not in ("references", "acknowledgements"))

    def page_at(self, position: int) -> int | None:
        """The page (from 1) that ``position`` is on, or ``None`` if pages are not known."""
        return bisect_right(self.page_starts, position) or None


class Document(_Model):
    """The text retrieved for one paper, and how it was obtained."""

    paper_key: str = Field(min_length=1)
    status: DocumentStatus
    text: str | None = None
    route: str | None = Field(default=None, description="Retrieval route, e.g. 'unpaywall'.")
    sections: tuple[Section, ...] = Field(default=(), description="See `ParsedText`.")
    page_starts: tuple[int, ...] = Field(default=(), description="See `ParsedText`.")

    @model_validator(mode="after")
    def _text_matches_status(self) -> Self:
        if (self.status == "unavailable") != (self.text is None):
            raise ValueError("text must be set unless status is 'unavailable'")
        if self.sections or self.page_starts:
            _ = self.parsed  # checks the positions
        return self

    @property
    def parsed(self) -> ParsedText:
        """The text with its sections and pages. Raises `ValueError` if there is no text."""
        if self.text is None:
            raise ValueError("a document without text has no sections or pages")
        return ParsedText(text=self.text, sections=self.sections, page_starts=self.page_starts)


# --- Evidence and reports -------------------------------------------------------------------


class SourceLocation(_Model):
    """Where in a source a piece of evidence or a claim comes from."""

    quote: str = Field(min_length=1)
    section: str | None = None
    page: int | None = Field(default=None, ge=1)
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check_span(self) -> Self:
        if (
            self.char_start is not None
            and self.char_end is not None
            and self.char_end < self.char_start
        ):
            raise ValueError("char_end must be greater than or equal to char_start")
        return self


class Evidence(_Model):
    """Structured evidence extracted from one paper."""

    paper_key: str = Field(min_length=1)
    full_text_status: Literal["full_text", "abstract_only"]
    question: str | None = None
    methods: str | None = None
    data: str | None = None
    key_results: str | None = None
    limitations: str | None = None
    summary: str | None = None
    locations: tuple[SourceLocation, ...] = ()


VerificationStatus = Literal["unverified", "supported", "partially_supported", "unsupported"]


class Claim(_Model):
    """One statement in a report and the papers cited for it."""

    text: str = Field(min_length=1)
    paper_keys: tuple[str, ...] = Field(min_length=1)
    locations: tuple[SourceLocation, ...] = ()
    verification: VerificationStatus = "unverified"


class ReportSection(_Model):
    heading: str = Field(min_length=1)
    claims: tuple[Claim, ...] = ()


class Report(_Model):
    """A synthesis report built from claims that cite papers."""

    question: str = Field(min_length=1)
    generated_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    sections: tuple[ReportSection, ...] = ()

    @property
    def cited_paper_keys(self) -> tuple[str, ...]:
        """Keys of all cited papers, deduplicated, in order of first citation."""
        keys = (key for s in self.sections for c in s.claims for key in c.paper_keys)
        return tuple(dict.fromkeys(keys))
