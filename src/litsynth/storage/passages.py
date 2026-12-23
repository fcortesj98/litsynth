"""Where the passages of the full texts are kept and searched (ADR 0021).

`PassageStore` is the interface; `LancePassageStore` keeps one LanceDB table in a local folder.
Everything in it comes from the texts in the registry, so it can always be built again.

LanceDB takes seconds to import, so it is imported only when a store is opened.
"""

import json
import logging
import shutil
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

from litsynth.core.errors import RetrievalError
from litsynth.core.models import SectionKind
from litsynth.retrieval.passages import Passage

if TYPE_CHECKING:
    from lancedb.query import LanceVectorQueryBuilder
    from lancedb.table import Table

logger = logging.getLogger(__name__)

_TABLE = "passages"
_SIGNATURE = "signature.json"
_TEXT_COLUMNS = ("text", "metadata")

#: A passage and how well it matches: higher is better.
Scored = list[tuple[str, float]]


@dataclass(frozen=True, slots=True)
class PassageRow:
    """A passage as it is stored."""

    paper_id: int
    #: Changes whenever the paper has to be indexed again.
    version: str
    year: int | None
    #: What the metadata ranking compares with the query: title, section, authors, venue, year.
    metadata: str
    passage: Passage
    vector: Sequence[float]

    @property
    def passage_id(self) -> str:
        return f"{self.paper_id}:{self.passage.start}"


@dataclass(frozen=True, slots=True)
class PassageFilter:
    """Which passages a search may return. ``None`` means any."""

    paper_ids: Collection[int] | None = None
    since_year: int | None = None
    kinds: Collection[SectionKind] | None = None

    def condition(self) -> str | None:
        parts = []
        if self.paper_ids is not None:
            parts.append(_is_in("paper_id", (str(int(i)) for i in sorted(self.paper_ids))))
        if self.since_year is not None:
            parts.append(f"year >= {int(self.since_year)}")
        if self.kinds is not None:
            parts.append(_is_in("kind", (_quoted(kind) for kind in sorted(self.kinds))))
        return " AND ".join(parts) or None


class PassageStore(Protocol):
    def versions(self) -> dict[int, str]:
        """The version of each indexed paper, by ``paper_id``."""
        ...

    def add(self, rows: Sequence[PassageRow]) -> None: ...

    def remove(self, paper_ids: Collection[int]) -> None:
        """Remove papers for good: nothing of their text stays on disk."""
        ...

    def refresh(self) -> None:
        """Bring the search indexes up to date, after adding rows."""
        ...

    def nearest(self, vector: Sequence[float], limit: int, only: PassageFilter) -> Scored:
        """Passages whose vector is closest."""
        ...

    def matching(
        self,
        query: str,
        limit: int,
        only: PassageFilter,
        *,
        column: Literal["text", "metadata"] = "text",
        among: Collection[str] | None = None,
    ) -> Scored:
        """Passages that share words with ``query``, optionally only ``among`` some IDs."""
        ...

    def get(self, passage_ids: Collection[str]) -> dict[str, tuple[int, Passage]]:
        """The ``paper_id`` and passage for each ID."""
        ...


class LancePassageStore:
    """A `PassageStore` in a local folder.

    ``signature`` says how the passages were made (model, sizes). If the folder was written with
    another one, it is emptied, since its vectors cannot be compared with new ones. Without a
    signature the folder is used as it is.
    """

    def __init__(
        self, path: Path, *, signature: str | None = None, hnsw_above: int = 50_000
    ) -> None:
        import lancedb

        self._path = path
        self._hnsw_above = hnsw_above
        with _wrapped("open"):
            if signature is not None and self._read_signature() != signature:
                if path.exists():
                    shutil.rmtree(path)
                path.mkdir(parents=True)
                (path / _SIGNATURE).write_text(json.dumps(signature), encoding="utf-8")
            self._db = lancedb.connect(str(path))
            self._table: Table | None = (
                self._db.open_table(_TABLE) if (path / f"{_TABLE}.lance").exists() else None
            )

    def _read_signature(self) -> str | None:
        try:
            return str(json.loads((self._path / _SIGNATURE).read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return None

    def __len__(self) -> int:
        return self._table.count_rows() if self._table is not None else 0

    def versions(self) -> dict[int, str]:
        if self._table is None:
            return {}
        with _wrapped("read"):
            rows = self._table.search().select(["paper_id", "version"]).limit(len(self)).to_arrow()
        return dict(zip(rows["paper_id"].to_pylist(), rows["version"].to_pylist(), strict=True))

    def add(self, rows: Sequence[PassageRow]) -> None:
        if not rows:
            return
        import pyarrow as pa

        schema = _schema(len(rows[0].vector))
        data = pa.Table.from_pylist([_to_record(row) for row in rows], schema=schema)
        with _wrapped("write"):
            if self._table is None:
                self._table = self._db.create_table(_TABLE, data)
            else:
                self._table.add(data)

    def remove(self, paper_ids: Collection[int]) -> None:
        """LanceDB only marks deleted rows and keeps old versions, so the table is written anew."""
        if self._table is None or not paper_ids:
            return
        import pyarrow as pa
        import pyarrow.compute as pc

        with _wrapped("write"):
            data = self._table.to_arrow()
            removed = pc.is_in(data["paper_id"], value_set=pa.array(sorted(paper_ids), pa.int64()))
            if not pc.any(removed).as_py():
                return
            kept = data.filter(pc.invert(removed)).combine_chunks()
            self._table = None
            self._db.drop_table(_TABLE)
            if kept.num_rows:
                self._table = self._db.create_table(_TABLE, kept)
        self.refresh()

    def refresh(self) -> None:
        if self._table is None:
            return
        from lancedb.index import FTS, HnswSq

        with _wrapped("index"):
            indexed = {column for index in self._table.list_indices() for column in index.columns}
            for column in _TEXT_COLUMNS:
                if column not in indexed:
                    self._table.create_index(
                        column, config=FTS(language="English", stem=True, remove_stop_words=True)
                    )
            if "vector" not in indexed and len(self) >= self._hnsw_above:
                self._table.create_index("vector", config=HnswSq(distance_type="dot"))
            if indexed:
                self._table.optimize()  # adds the new rows to the indexes

    def nearest(self, vector: Sequence[float], limit: int, only: PassageFilter) -> Scored:
        if self._table is None:
            return []
        with _wrapped("search"):
            search = self._table.search(
                list(vector), query_type="vector", vector_column_name="vector"
            )
            query = (
                cast("LanceVectorQueryBuilder", search)
                .distance_type("dot")
                .refine_factor(10)  # compares the best ones again with their exact vectors
                .select(["passage_id", "_distance"])
                .limit(limit)
            )
            if (condition := only.condition()) is not None:
                query = query.where(condition, prefilter=True)
            return [(row["passage_id"], -row["_distance"]) for row in query.to_list()]

    def matching(
        self,
        query: str,
        limit: int,
        only: PassageFilter,
        *,
        column: Literal["text", "metadata"] = "text",
        among: Collection[str] | None = None,
    ) -> Scored:
        if self._table is None or not query.strip() or (among is not None and not among):
            return []
        conditions = [only.condition()]
        if among is not None:
            conditions.append(_is_in("passage_id", (_quoted(i) for i in sorted(among))))
        condition = " AND ".join(c for c in conditions if c)
        with _wrapped("search"):
            search = (
                self._table.search(query, query_type="fts", fts_columns=column)
                .select(["passage_id", "_score"])
                .limit(limit)
            )
            if condition:
                search = search.where(condition, prefilter=True)
            # A word that is in every passage scores 0 and says nothing.
            return [(r["passage_id"], r["_score"]) for r in search.to_list() if r["_score"] > 0]

    def get(self, passage_ids: Collection[str]) -> dict[str, tuple[int, Passage]]:
        if self._table is None or not passage_ids:
            return {}
        columns = ["passage_id", "paper_id", *Passage.model_fields]
        with _wrapped("read"):
            rows = (
                self._table.search()
                .where(_is_in("passage_id", (_quoted(i) for i in sorted(passage_ids))))
                .select(columns)
                .limit(len(passage_ids))
                .to_list()
            )
        return {
            row["passage_id"]: (
                row["paper_id"],
                Passage.model_validate({name: row[name] for name in Passage.model_fields}),
            )
            for row in rows
        }


def _schema(dimension: int) -> Any:
    import pyarrow as pa

    return pa.schema(
        [
            ("passage_id", pa.string()),
            ("paper_id", pa.int64()),
            ("version", pa.string()),
            ("year", pa.int32()),
            ("metadata", pa.string()),
            ("text", pa.string()),
            ("start", pa.int64()),
            ("end", pa.int64()),
            ("section", pa.string()),
            ("kind", pa.string()),
            ("page", pa.int32()),
            ("vector", pa.list_(pa.float32(), dimension)),
        ]
    )


def _to_record(row: PassageRow) -> dict[str, Any]:
    return {
        "passage_id": row.passage_id,
        "paper_id": row.paper_id,
        "version": row.version,
        "year": row.year,
        "metadata": row.metadata,
        "vector": list(row.vector),
        **row.passage.model_dump(),
    }


def _quoted(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _is_in(column: str, values: Iterator[str]) -> str:
    listed = ", ".join(values)
    return f"{column} IN ({listed})" if listed else "false"


@contextmanager
def _wrapped(action: str) -> Iterator[None]:
    """LanceDB raises many types of errors, from Rust and from Arrow."""
    try:
        yield
    except Exception as error:
        raise RetrievalError(f"cannot {action} the passage index: {error}") from error
