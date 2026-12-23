"""Index the saved full texts, and find the passages about something (ADR 0021).

`PassageIndex` keeps a `PassageStore` in step with the texts in the registry, and combines three
rankings: meaning (vectors), keywords in the passage, and metadata of its paper and section.
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from litsynth.core.models import Paper
from litsynth.retrieval.config import Ranking, RetrievalConfig
from litsynth.retrieval.embedder import Embedder
from litsynth.retrieval.fusion import fuse, places
from litsynth.retrieval.passages import Passage, split_passages
from litsynth.storage.passages import (
    LancePassageStore,
    PassageFilter,
    PassageRow,
    PassageStore,
)
from litsynth.storage.registry import PaperRegistry, TextInfo

#: Change it when passages are split or described in another way: the index is then rebuilt.
_LAYOUT_VERSION = 1
_ANY = PassageFilter()


def signature(config: RetrievalConfig, embedder: Embedder) -> str:
    """Says how passages and vectors were made. Another signature means another index."""
    sizes = config.passages
    return f"v{_LAYOUT_VERSION} {embedder.name} {sizes.max_tokens}/{sizes.overlap_tokens}"


def open_index(
    registry: PaperRegistry, path: Path, embedder: Embedder, config: RetrievalConfig
) -> "PassageIndex":
    """The index of the texts in ``registry``, kept in the folder ``path``."""
    store = LancePassageStore(
        path, signature=signature(config, embedder), hnsw_above=config.search.hnsw_above
    )
    return PassageIndex(registry, store, embedder, config)


@dataclass(frozen=True, slots=True)
class Hit:
    """A passage found, best first in a list of them."""

    paper_id: int
    paper: Paper
    passage: Passage
    score: float
    #: Its place in each ranking that found it.
    places: dict[Ranking, int]


class PassageIndex:
    def __init__(
        self,
        registry: PaperRegistry,
        store: PassageStore,
        embedder: Embedder,
        config: RetrievalConfig,
    ) -> None:
        self._registry = registry
        self._store = store
        self._embedder = embedder
        self._config = config

    def sync(self, on_paper: Callable[[int, int, str], None] | None = None) -> int:
        """Index new and changed texts, drop deleted ones, and return how many were indexed.

        ``on_paper`` is told the number, the total and the title before each paper. Papers already
        done stay done if this is interrupted.
        """
        saved = {info.paper_id: info for info in self._registry.list_texts()}
        wanted = {paper_id: _version(info) for paper_id, info in saved.items()}
        current = self._store.versions()
        self._store.remove([i for i, version in current.items() if wanted.get(i) != version])
        missing = [i for i, version in wanted.items() if current.get(i) != version]
        for number, paper_id in enumerate(missing, start=1):
            if on_paper is not None:
                on_paper(number, len(missing), saved[paper_id].title)
            self._store.add(self._rows(saved[paper_id], wanted[paper_id]))
        if missing:
            self._store.refresh()
        return len(missing)

    def search(self, query: str, *, limit: int = 10, only: PassageFilter = _ANY) -> list[Hit]:
        """The best passages for ``query``, by the fused rankings."""
        settings = self._config.search
        weights = {name: weight for name, weight in settings.weights.items() if weight > 0}
        rankings: dict[Ranking, dict[str, int]] = {}
        if "meaning" in weights:
            vector = self._embedder.embed_query(query)
            rankings["meaning"] = places(self._store.nearest(vector, settings.candidates, only))
        if "keywords" in weights:
            rankings["keywords"] = places(self._store.matching(query, settings.candidates, only))
        if "metadata" in weights:
            # All passages of a paper have nearly the same metadata, so it only orders the
            # passages that the other rankings found.
            found = sorted({passage_id for ranking in rankings.values() for passage_id in ranking})
            rankings["metadata"] = places(
                self._store.matching(query, len(found), only, column="metadata", among=found)
            )
        best = fuse(rankings, weights, k=settings.rank_constant)[:limit]
        passages = self._store.get([passage_id for passage_id, _ in best])
        hits = []
        for passage_id, score in best:
            paper_id, passage = passages[passage_id]
            paper = self._registry.get(paper_id)
            if paper is None:  # not in this registry: the index belongs to another one
                continue
            placed = {name: r[passage_id] for name, r in rankings.items() if passage_id in r}
            hits.append(Hit(paper_id, paper, passage, score, placed))
        return hits

    def _rows(self, info: TextInfo, version: str) -> list[PassageRow]:
        stored = self._registry.texts([info.paper_id]).get(info.paper_id)
        if stored is None:
            return []
        sizes = self._config.passages
        passages = split_passages(
            stored.parsed,
            self._embedder.count_tokens,
            max_tokens=sizes.max_tokens,
            overlap_tokens=sizes.overlap_tokens,
        )
        paper = info.paper
        # The titles give a passage its context: "it improves by 3%" says nothing alone.
        vectors = self._embedder.embed_passages(
            ["\n".join(filter(None, (paper.title, p.section, p.text))) for p in passages]
        )
        authors = ", ".join(author.name for author in paper.authors)
        return [
            PassageRow(
                paper_id=info.paper_id,
                version=version,
                year=paper.year,
                metadata=". ".join(
                    str(part)
                    for part in (paper.title, passage.section, authors, paper.venue, paper.year)
                    if part
                ),
                passage=passage,
                vector=vector,
            )
            for passage, vector in zip(passages, vectors, strict=True)
        ]


def _version(info: TextInfo) -> str:
    """Changes if the text was saved again, or the metadata that is indexed with it changed."""
    paper = info.paper
    authors = [author.name for author in paper.authors]
    parts = [info.saved_at.isoformat(), paper.title, authors, paper.venue, paper.year]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]
