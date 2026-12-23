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
from urllib.parse import parse_qs, unquote, urlsplit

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


# --- Links ----------------------------------------------------------------------------------

#: DOIs of preprint servers, which differ from the DOI of the published paper: SSRN,
#: Preprints.org, ChemRxiv, Research Square. (arXiv DOIs are stored as ``arxiv``. bioRxiv shares
#: its prefix with a journal publisher, so it is left out.)
_PREPRINT_DOI_PREFIXES = ("10.2139/ssrn.", "10.20944/", "10.26434/", "10.21203/")

#: A DOI inside a path. ``10.2024/`` is far more often a month and year than a DOI prefix.
_DOI_IN_PATH_RE = re.compile(r"/(10\.(?!20[0-3]\d/)\d{4,9}/[^\s?#]+)")
#: What publishers add after the DOI in their links.
_DOI_TRAILER_RE = re.compile(
    r"(?:/(?:full|fulltext|full-text|pdf|epdf|pdfplus|html|abstract|meta|summary|references))+$"
    r"|\.(?:pdf|html?|full)$",
    re.IGNORECASE,
)
_ARXIV_PATH_RE = re.compile(r"^/(?:abs|pdf|html)/(.+)$")
_S2_PATH_RE = re.compile(r"^/paper/(?:[^/]+/)?([0-9a-f]{40})$", re.IGNORECASE)
_PMID_PATH_RE = re.compile(r"^/(\d{1,9})$")
_PMCID_PATH_RE = re.compile(r"^/(?:pmc/)?articles/(PMC\d{1,9})(?:/|$)", re.IGNORECASE)
#: Hosts whose links hold a DOI followed by a number of their own, so its end is unknown.
_NO_DOI_HOSTS = frozenset({"academic.oup.com"})


def is_preprint_doi(doi: str) -> bool:
    """True if a canonical ``doi`` belongs to a preprint server."""
    return doi.startswith(_PREPRINT_DOI_PREFIXES)


def _host_and_path(url: str) -> tuple[str, str, str] | None:
    """Host without ``www.``, decoded path without its last slash, and query of a web link."""
    try:
        parts = urlsplit(url.strip())
        host = (parts.hostname or "").removeprefix("www.")
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not host:
        return None
    return host, unquote(parts.path).rstrip("/"), parts.query


def ids_from_url(url: str) -> dict[str, str]:
    """The identifier that a link to a paper contains, as ``{id_type: value}``, or ``{}``."""
    link = _host_and_path(url)
    if link is None:
        return {}
    host, path, query = link
    try:
        if host in ("arxiv.org", "export.arxiv.org"):
            match = _ARXIV_PATH_RE.match(path)
            return {"arxiv": normalize_arxiv_id(match[1])} if match else {}
        if host == "semanticscholar.org":
            match = _S2_PATH_RE.match(path)
            return {"s2": normalize_s2_id(match[1])} if match else {}
        if host == "pubmed.ncbi.nlm.nih.gov":
            match = _PMID_PATH_RE.match(path)
            return {"pmid": normalize_pmid(match[1])} if match else {}
        if host in ("pmc.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov"):
            match = _PMCID_PATH_RE.match(path)
            return {"pmcid": normalize_pmcid(match[1])} if match else {}
        if host in _NO_DOI_HOSTS:
            return {}
        match = _DOI_IN_PATH_RE.search(path)
        if match:
            return {"doi": normalize_doi(_DOI_TRAILER_RE.sub("", match[1]))}
        named = parse_qs(query)
        for value in (*named.get("doi", ()), *named.get("id", ())):  # e.g. PLOS
            if _DOI_RE.fullmatch(value):
                return {"doi": normalize_doi(value)}
    except InvalidIdentifierError:
        pass
    return {}


def canonical_link(url: str) -> str | None:
    """A matching key for a link, or ``None`` if it isn't a page of its own (e.g. a home page).

    Ignores the scheme, ``www.``, a last slash, the fragment and ScienceDirect's ``/abs/``.
    """
    link = _host_and_path(url)
    if link is None or not link[1]:
        return None
    host, path, query = link
    if host == "sciencedirect.com":
        path = path.replace("/article/abs/pii/", "/article/pii/")
    return f"{host}{path}?{query}" if query else f"{host}{path}"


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


_SITE = (
    r"(?:Frontiers|ScienceDirect|Semantic Scholar|PubMed|PMC|SpringerLink|Springer Nature Link"
    r"|Nature|Wiley Online Library|IEEE Xplore|ACS Publications|ResearchGate|arXiv|MDPI)"
)
_SITE_NAME_RE = re.compile(rf"^(?:{_SITE}\s+\|\s+|\(PDF\)\s+)|\s+[|\u2013-]\s+{_SITE}$")


def strip_site_name(title: str) -> str:
    """A web page's title without the name of a known publisher or paper site around it."""
    return _SITE_NAME_RE.sub("", title).strip() or title
