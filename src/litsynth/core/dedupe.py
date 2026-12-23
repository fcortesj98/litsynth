"""Deduplication of papers returned by several sources.

Plain Python, no LLM. The rules are recorded in ADR 0002
(``docs/adr/0002-paper-identity-and-deduplication.md``), updated by ADR 0017
(``docs/adr/0017-web-results-and-preprints.md``):

1. Papers that share any normalized identifier are the same work.
2. Groups with the same link also merge if one of them has no identifier.
3. Groups with the same normalized title also merge if their years differ by at most one, their
   first authors match (when both are known), and they carry no conflicting identifiers. This
   joins a preprint with its published version.
4. Each group is merged with `merge_papers`, preferring published metadata.
"""

from collections.abc import Iterable, Sequence

from litsynth.core.ids import canonical_link, is_preprint_doi, normalize_title
from litsynth.core.models import ID_PRIORITY, WEB_PAGE, Paper, PaperIds

#: Longest final word in capitals read as initials ("Lovelace AB").
MAX_INITIALS = 3


def deduplicate(papers: Iterable[Paper]) -> list[Paper]:
    """Merge duplicate papers. Output order follows each work's first appearance in the input."""
    items = list(papers)
    groups = _group_by_identifier(items)
    clusters = _merge_by_link_or_title([[items[i] for i in group] for group in groups])
    return [merge_papers(cluster) for cluster in clusters]


def merge_papers(papers: Sequence[Paper]) -> Paper:
    """Merge records of the same work into one `Paper`.

    Published metadata wins: records are ranked peer-reviewed first, then records with a
    published DOI, then the rest, then web pages, keeping input order within a rank. Identifiers,
    venue, publication type, year, title and URL come from the best-ranked record that has them;
    the abstract is the longest; the citation count is the highest; a paper is retracted if any
    record says so. A web page gives its type and abstract only if there is nothing better.
    """
    if not papers:
        raise ValueError("merge_papers needs at least one paper")
    if len(papers) == 1:
        return papers[0]
    ranked = sorted(papers, key=_publication_rank)

    ids = PaperIds.model_validate(
        {t: _first(getattr(p.ids, t) for p in ranked) for t in ID_PRIORITY}
    )
    scholarly = [p for p in ranked if p.publication_type != WEB_PAGE]
    abstracts = [p.abstract for p in scholarly if p.abstract] or [
        p.abstract for p in ranked if p.abstract
    ]
    citations = [p.citation_count for p in papers if p.citation_count is not None]
    return Paper(
        ids=ids,
        title=ranked[0].title,
        authors=max((p.authors for p in ranked), key=len),
        year=_first(p.year for p in ranked),
        venue=_first(p.venue for p in ranked),
        publication_type=_first(p.publication_type for p in scholarly or ranked),
        abstract=max(abstracts, key=len) if abstracts else None,
        url=_first(p.url for p in ranked),
        is_peer_reviewed=_first(p.is_peer_reviewed for p in ranked),
        is_retracted=_any_true(p.is_retracted for p in papers),
        is_open_access=_any_true(p.is_open_access for p in papers),
        citation_count=max(citations) if citations else None,
        sources=frozenset().union(*(p.sources for p in papers)),
    )


# --- Grouping -------------------------------------------------------------------------------


def _group_by_identifier(items: list[Paper]) -> list[list[int]]:
    """Union-find over shared identifiers; groups are ordered by first member."""
    parent = list(range(len(items)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict[tuple[str, str], int] = {}
    for index, paper in enumerate(items):
        for identifier in paper.ids.items():
            first = owner.setdefault(identifier, index)
            root_a, root_b = find(first), find(index)
            if root_a != root_b:
                parent[max(root_a, root_b)] = min(root_a, root_b)

    groups: dict[int, list[int]] = {}
    for index in range(len(items)):
        groups.setdefault(find(index), []).append(index)
    return list(groups.values())


def _merge_by_link_or_title(groups: list[list[Paper]]) -> list[list[Paper]]:
    """Join identifier groups that have the same link, or describe the same work by title."""
    clusters: list[list[Paper]] = []
    merged: list[Paper] = []
    by_title: dict[str, list[int]] = {}
    by_link: dict[str, list[int]] = {}
    for group in groups:
        candidate = merge_papers(group)
        title = normalize_title(candidate.title)
        links = {link for p in group if p.url and (link := canonical_link(p.url))}
        same_link = (c for link in sorted(links) for c in by_link.get(link, []))
        target = next((c for c in same_link if _one_without_ids(merged[c], candidate)), None)
        if target is None and title:
            target = next(
                (c for c in by_title.get(title, []) if _same_work(merged[c], candidate)), None
            )
        if target is None:
            target = len(clusters)
            clusters.append(list(group))
            merged.append(candidate)
        else:
            clusters[target].extend(group)
            merged[target] = merge_papers(clusters[target])
        for link in links:
            by_link.setdefault(link, []).append(target)
        if title:
            by_title.setdefault(title, []).append(target)
    return clusters


def is_title_match(a: Paper, b: Paper) -> bool:
    """True if two records are the same work by the title rule of ADR 0002 and ADR 0017.

    Same non-empty normalized title, years at most one apart, matching first authors,
    and no conflicting identifiers. Used across runs by the paper registry.
    """
    title = normalize_title(a.title)
    return bool(title) and title == normalize_title(b.title) and _same_work(a, b)


def _same_work(a: Paper, b: Paper) -> bool:
    """Title-match guard: compatible years and first authors, no conflicting identifiers."""
    if a.year is not None and b.year is not None and abs(a.year - b.year) > 1:
        return False
    if a.authors and b.authors and not _same_author(a.authors[0].name, b.authors[0].name):
        return False
    return not _conflicting(a.ids, b.ids)


def _one_without_ids(a: Paper, b: Paper) -> bool:
    return not any(a.ids.items()) or not any(b.ids.items())


def _conflicting(a: PaperIds, b: PaperIds) -> bool:
    """Whether the identifiers say these are different works.

    A preprint has its own DOI, and OpenAlex and Semantic Scholar may list it apart from the
    published paper, so those identifiers may differ when either record is a preprint.
    """
    if _is_preprint(a) or _is_preprint(b):
        own = {"doi": None, "openalex": None, "s2": None}
        a, b = a.model_copy(update=own), b.model_copy(update=own)
    return a.conflicts_with(b)


def _is_preprint(ids: PaperIds) -> bool:
    return is_preprint_doi(ids.doi) if ids.doi else ids.arxiv is not None


def _same_author(a: str, b: str) -> bool:
    """Whether one name's surname is in the other: sources write "Ada Lovelace", "Lovelace A"."""
    names = [set(normalize_title(name).split()) for name in (a, b)]
    surnames = [_surname(a), _surname(b)]
    if not all(surnames):
        return True  # unknown, e.g. a name with no letters
    return surnames[0] <= names[1] or surnames[1] <= names[0]


def _surname(name: str) -> set[str]:
    """Words of the surname: before a comma, or before final initials, else the last word."""
    if "," in name:
        return set(normalize_title(name.split(",", 1)[0]).split())
    words = name.split()
    last = words[-1].replace(".", "").replace("-", "") if words else ""
    initials = len(words) > 1 and len(last) <= MAX_INITIALS and last.isupper()
    return set(normalize_title(" ".join(words[:-1] if initials else words[-1:])).split())


# --- Merge helpers --------------------------------------------------------------------------


def _publication_rank(paper: Paper) -> int:
    if paper.publication_type == WEB_PAGE:
        return 3
    if paper.is_peer_reviewed:
        return 0
    return 1 if paper.ids.doi and not is_preprint_doi(paper.ids.doi) else 2


def _first[T](values: Iterable[T | None]) -> T | None:
    return next((v for v in values if v is not None), None)


def _any_true(values: Iterable[bool | None]) -> bool | None:
    known = [v for v in values if v is not None]
    return any(known) if known else None
