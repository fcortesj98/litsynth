"""Deduplication of papers returned by several sources.

Plain Python, no LLM. The rules are recorded in ADR 0002
(``docs/adr/0002-paper-identity-and-deduplication.md``):

1. Papers that share any normalized identifier are the same work.
2. Groups with the same normalized title also merge if their years differ by at most one, their
   first authors' surnames match (when both are known), and they carry no conflicting
   identifiers. This joins an arXiv preprint with its published version.
3. Each group is merged with `merge_papers`, preferring published metadata.
"""

from collections.abc import Iterable, Sequence

from litsynth.core.ids import normalize_title
from litsynth.core.models import ID_PRIORITY, Paper, PaperIds


def deduplicate(papers: Iterable[Paper]) -> list[Paper]:
    """Merge duplicate papers. Output order follows each work's first appearance in the input."""
    items = list(papers)
    groups = _group_by_identifier(items)
    clusters = _merge_by_title([[items[i] for i in group] for group in groups])
    return [merge_papers(cluster) for cluster in clusters]


def merge_papers(papers: Sequence[Paper]) -> Paper:
    """Merge records of the same work into one `Paper`.

    Published metadata wins: records are ranked peer-reviewed first, then records with a
    (non-arXiv) DOI, then the rest, keeping input order within a rank. Identifiers, venue,
    publication type, year, title and URL come from the best-ranked record that has them; the
    abstract is the longest; the citation count is the highest; a paper is retracted if any
    record says so.
    """
    if not papers:
        raise ValueError("merge_papers needs at least one paper")
    if len(papers) == 1:
        return papers[0]
    ranked = sorted(papers, key=_publication_rank)

    ids = PaperIds.model_validate(
        {t: _first(getattr(p.ids, t) for p in ranked) for t in ID_PRIORITY}
    )
    abstracts = [p.abstract for p in papers if p.abstract]
    citations = [p.citation_count for p in papers if p.citation_count is not None]
    return Paper(
        ids=ids,
        title=ranked[0].title,
        authors=max((p.authors for p in ranked), key=len),
        year=_first(p.year for p in ranked),
        venue=_first(p.venue for p in ranked),
        publication_type=_first(p.publication_type for p in ranked),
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


def _merge_by_title(groups: list[list[Paper]]) -> list[list[Paper]]:
    """Join identifier groups that describe the same work under the same title."""
    clusters: list[list[Paper]] = []
    merged: list[Paper] = []
    by_title: dict[str, list[int]] = {}
    for group in groups:
        candidate = merge_papers(group)
        title = normalize_title(candidate.title)
        target = None
        if title:
            target = next(
                (c for c in by_title.get(title, []) if _same_work(merged[c], candidate)), None
            )
        if target is None:
            clusters.append(list(group))
            merged.append(candidate)
            if title:
                by_title.setdefault(title, []).append(len(clusters) - 1)
        else:
            clusters[target].extend(group)
            merged[target] = merge_papers(clusters[target])
    return clusters


def is_title_match(a: Paper, b: Paper) -> bool:
    """True if two records are the same work by the title rule of ADR 0002.

    Same non-empty normalized title, years at most one apart, matching first-author surnames,
    and no conflicting identifiers. Used across runs by the paper registry.
    """
    title = normalize_title(a.title)
    return bool(title) and title == normalize_title(b.title) and _same_work(a, b)


def _same_work(a: Paper, b: Paper) -> bool:
    """Title-match guard: compatible years and first authors, no conflicting identifiers."""
    if a.year is not None and b.year is not None and abs(a.year - b.year) > 1:
        return False
    if a.authors and b.authors and _surname(a.authors[0].name) != _surname(b.authors[0].name):
        return False
    return not a.ids.conflicts_with(b.ids)


def _surname(name: str) -> str:
    """Surname for matching: text before a comma ("Lovelace, Ada"), else the last word."""
    family = name.split(",", 1)[0] if "," in name else (name.split() or [""])[-1]
    return normalize_title(family)


# --- Merge helpers --------------------------------------------------------------------------


def _publication_rank(paper: Paper) -> int:
    if paper.is_peer_reviewed:
        return 0
    if paper.ids.doi is not None:  # arXiv DOIs are stored as arxiv, so this is a published DOI
        return 1
    return 2


def _first[T](values: Iterable[T | None]) -> T | None:
    return next((v for v in values if v is not None), None)


def _any_true(values: Iterable[bool | None]) -> bool | None:
    known = [v for v in values if v is not None]
    return any(known) if known else None
