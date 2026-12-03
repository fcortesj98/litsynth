"""Normalization of scholarly identifiers.

Each ``normalize_*`` function accepts the forms commonly returned by APIs and users (bare IDs,
prefixed IDs, URLs) and returns one canonical form, or raises `InvalidIdentifierError`.
Canonical forms:

- DOI:      lowercase, no resolver prefix          ``10.1000/xyz``
- arXiv:    no prefix, no version                   ``2401.01234``, ``hep-th/9901001``
- OpenAlex: work ID, uppercase ``W``                ``W2741809807``
- S2:       40-char lowercase hex paper ID
- PMID:     digits, no leading zeros                ``12345678``
- PMCID:    ``PMC`` + digits                        ``PMC1234567``
- ORCID:    ``0000-0002-1825-0097``
"""

import re
import unicodedata
from urllib.parse import unquote

from litsynth.core.errors import InvalidIdentifierError

# --- DOI ------------------------------------------------------------------------------------

_DOI_PREFIX_RE = re.compile(r"^(?:https?://)?(?:dx\.)?doi\.org/|^doi:\s*", re.IGNORECASE)
_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
_ARXIV_DOI_PREFIX = "10.48550/arxiv."


def normalize_doi(raw: str) -> str:
    """Return the canonical (lowercase, prefix-free) form of a DOI."""
    value = _DOI_PREFIX_RE.sub("", unquote(raw.strip())).strip().lower()
    if not _DOI_RE.fullmatch(value):
        raise InvalidIdentifierError("doi", raw)
    return value


def arxiv_id_from_doi(raw_doi: str) -> str | None:
    """Return the arXiv ID for an arXiv DataCite DOI (``10.48550/arXiv.<id>``), else ``None``."""
    try:
        doi = normalize_doi(raw_doi)
    except InvalidIdentifierError:
        return None
    if not doi.startswith(_ARXIV_DOI_PREFIX):
        return None
    try:
        return normalize_arxiv_id(doi.removeprefix(_ARXIV_DOI_PREFIX))
    except InvalidIdentifierError:
        return None


# --- arXiv ----------------------------------------------------------------------------------

_ARXIV_PREFIX_RE = re.compile(
    r"^(?:https?://)?(?:www\.|export\.)?arxiv\.org/(?:abs|pdf)/|^arxiv:\s*", re.IGNORECASE
)
_ARXIV_NEW = r"\d{4}\.\d{4,5}"
_ARXIV_OLD = r"[a-z][a-z-]*(?:\.[a-z]{2})?/\d{7}"
_ARXIV_RE = re.compile(rf"^(?P<id>{_ARXIV_NEW}|{_ARXIV_OLD})(?:v(?P<version>\d+))?$", re.IGNORECASE)


def _parse_arxiv(raw: str) -> re.Match[str]:
    value = _ARXIV_PREFIX_RE.sub("", raw.strip()).strip()
    if value.lower().endswith(".pdf"):
        value = value[: -len(".pdf")]
    match = _ARXIV_RE.fullmatch(value)
    if match is None:
        raise InvalidIdentifierError("arxiv", raw)
    return match


def normalize_arxiv_id(raw: str) -> str:
    """Return the canonical arXiv ID, without version suffix."""
    arxiv_id = _parse_arxiv(raw)["id"]
    if "/" not in arxiv_id:
        return arxiv_id
    archive, number = arxiv_id.split("/")
    if "." in archive:  # e.g. math.GT/0309136: archive lowercase, subject class uppercase
        name, subject = archive.split(".")
        archive = f"{name.lower()}.{subject.upper()}"
    else:
        archive = archive.lower()
    return f"{archive}/{number}"


def arxiv_version(raw: str) -> int | None:
    """Return the version number in an arXiv ID (``2401.01234v3`` -> 3), or ``None``."""
    version = _parse_arxiv(raw)["version"]
    return int(version) if version is not None else None


# --- OpenAlex, Semantic Scholar, PubMed -------------------------------------------------------

_OPENALEX_RE = re.compile(
    r"^(?:https?://(?:api\.)?openalex\.org/(?:works/)?)?(W\d+)$", re.IGNORECASE
)
_S2_RE = re.compile(
    r"^(?:https?://(?:www\.)?semanticscholar\.org/paper/(?:[^/]+/)?)?([0-9a-f]{40})$",
    re.IGNORECASE,
)
_PMID_RE = re.compile(
    r"^(?:pmid:\s*|https?://pubmed\.ncbi\.nlm\.nih\.gov/)?(\d{1,9})/?$", re.IGNORECASE
)
_PMCID_RE = re.compile(
    r"^(?:pmcid:\s*|https?://(?:www\.)?ncbi\.nlm\.nih\.gov/pmc/articles/)?(?:pmc)?(\d{1,9})/?$",
    re.IGNORECASE,
)
_ORCID_RE = re.compile(r"^(?:https?://orcid\.org/)?(\d{4}-\d{4}-\d{4}-\d{3}[\dX])$", re.IGNORECASE)


def _match_group(pattern: re.Pattern[str], id_type: str, raw: str) -> str:
    match = pattern.fullmatch(raw.strip())
    if match is None:
        raise InvalidIdentifierError(id_type, raw)
    return match.group(1)


def normalize_openalex_id(raw: str) -> str:
    """Return the canonical OpenAlex work ID (``W`` + digits)."""
    return _match_group(_OPENALEX_RE, "openalex", raw).upper()


def normalize_s2_id(raw: str) -> str:
    """Return the canonical Semantic Scholar paper ID (40 lowercase hex characters)."""
    return _match_group(_S2_RE, "s2", raw).lower()


def normalize_pmid(raw: str) -> str:
    """Return the canonical PubMed ID (digits, no leading zeros)."""
    number = int(_match_group(_PMID_RE, "pmid", raw))
    if number == 0:
        raise InvalidIdentifierError("pmid", raw)
    return str(number)


def normalize_pmcid(raw: str) -> str:
    """Return the canonical PubMed Central ID (``PMC`` + digits)."""
    number = int(_match_group(_PMCID_RE, "pmcid", raw))
    if number == 0:
        raise InvalidIdentifierError("pmcid", raw)
    return f"PMC{number}"


def normalize_orcid(raw: str) -> str:
    """Return the canonical ORCID iD (``0000-0002-1825-0097``)."""
    return _match_group(_ORCID_RE, "orcid", raw).upper()


# --- Titles ---------------------------------------------------------------------------------

_TAG_RE = re.compile(r"<[^>]+>")
_NON_WORD_RE = re.compile(r"[\W_]+")


def normalize_title(title: str) -> str:
    """Return a matching key for a title (not for display).

    Strips markup and accents, case-folds, and replaces punctuation runs with single spaces.
    """
    text = unicodedata.normalize("NFKD", _TAG_RE.sub(" ", title))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return _NON_WORD_RE.sub(" ", text.casefold()).strip()
