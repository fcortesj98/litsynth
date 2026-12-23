"""SQLite registry of every paper litsynth has seen, across runs.

The registry gives each work a durable integer ``paper_id`` and remembers which run first saw it,
which is what "only papers new since the last run" builds on. Matching follows ADR 0002: a paper
is the same work as a stored one if they share any canonical identifier, or failing that, if
they pass the title rule (`litsynth.core.dedupe.is_title_match`). See ADR 0003 for the schema.

It also keeps, per research brief, the screening decision of each paper and the queries already run
(ADR 0018), and the full text of papers, whatever the brief (ADR 0020).
`litsynth.storage.memory.BriefMemory` uses them so later runs add to earlier ones.

The API is synchronous (stdlib ``sqlite3``). Async callers use ``asyncio.to_thread``; a lock
serializes access, so one registry can be shared between threads.
"""

import json
import logging
import sqlite3
import threading
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Self

from pydantic import ValidationError

from litsynth.core.dedupe import is_title_match, merge_papers
from litsynth.core.errors import RegistryError
from litsynth.core.ids import normalize_title
from litsynth.core.models import Paper, PaperIds, ParsedText
from litsynth.screening.models import ScreeningDecision

logger = logging.getLogger(__name__)

MEMORY = ":memory:"

#: Ordered migrations. Migration ``n`` (0-based) moves the schema to ``user_version = n + 1``.
#: Never edit a released migration; append a new one.
_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE runs (
        run_id     TEXT PRIMARY KEY,
        started_at TEXT NOT NULL,
        query      TEXT NOT NULL
    );
    CREATE TABLE papers (
        paper_id      INTEGER PRIMARY KEY,
        data_json     TEXT NOT NULL,
        title_norm    TEXT NOT NULL,
        first_seen_at TEXT NOT NULL,
        last_seen_at  TEXT NOT NULL,
        first_run_id  TEXT NOT NULL REFERENCES runs (run_id)
    );
    CREATE INDEX papers_title_norm ON papers (title_norm);
    CREATE INDEX papers_first_run_id ON papers (first_run_id);
    CREATE TABLE paper_ids (
        id_type  TEXT NOT NULL,
        id_value TEXT NOT NULL,
        paper_id INTEGER NOT NULL REFERENCES papers (paper_id),
        PRIMARY KEY (id_type, id_value)
    );
    CREATE INDEX paper_ids_paper_id ON paper_ids (paper_id);
    """,
    """
    CREATE TABLE decisions (
        brief_key       TEXT NOT NULL,
        paper_id        INTEGER NOT NULL REFERENCES papers (paper_id),
        first_run_id    TEXT NOT NULL REFERENCES runs (run_id),
        decision_json   TEXT NOT NULL,
        had_abstract    INTEGER NOT NULL,
        full_text_tried INTEGER NOT NULL,
        PRIMARY KEY (brief_key, paper_id)
    );
    """,
    """
    CREATE TABLE queries (
        query_id     INTEGER PRIMARY KEY,
        brief_key    TEXT NOT NULL,
        agent        TEXT NOT NULL,
        text         TEXT NOT NULL,
        first_run_id TEXT NOT NULL REFERENCES runs (run_id),
        UNIQUE (brief_key, agent, text)
    );
    """,
    """
    CREATE TABLE texts (
        paper_id    INTEGER PRIMARY KEY REFERENCES papers (paper_id),
        route       TEXT NOT NULL,
        text        TEXT NOT NULL,
        layout_json TEXT NOT NULL,
        saved_at    TEXT NOT NULL
    );
    CREATE INDEX texts_route ON texts (route);
    """,
)
SCHEMA_VERSION = len(_MIGRATIONS)


@dataclass(frozen=True, slots=True)
class RecordResult:
    """Outcome of recording one paper: its durable ID, the stored version, and whether it is new."""

    paper_id: int
    paper: Paper
    is_new: bool


@dataclass(frozen=True, slots=True)
class StoredDecision:
    """The decision on one paper for one brief, and what it was based on."""

    paper: Paper
    decision: ScreeningDecision
    had_abstract: bool
    full_text_tried: bool


@dataclass(frozen=True, slots=True)
class StoredText:
    """A paper's full text with its sections and pages, and the route it came from."""

    parsed: ParsedText
    route: str


@dataclass(frozen=True, slots=True)
class TextInfo:
    """A saved full text, without the text."""

    paper_id: int
    paper: Paper
    route: str
    characters: int
    saved_at: datetime

    @property
    def title(self) -> str:
        return self.paper.title


def _utc_now() -> datetime:
    return datetime.now(UTC)


class PaperRegistry:
    """Registry of seen papers, backed by one SQLite database file (or memory)."""

    def __init__(
        self, path: Path | str = MEMORY, *, clock: Callable[[], datetime] = _utc_now
    ) -> None:
        self._clock = clock
        self._lock = threading.RLock()
        location = str(path)
        if location != MEMORY:
            Path(location).parent.mkdir(parents=True, exist_ok=True)
        try:
            # Autocommit mode: transactions are explicit (see _transaction).
            self._conn = sqlite3.connect(location, isolation_level=None, check_same_thread=False)
        except sqlite3.Error as error:
            raise RegistryError(f"cannot open paper registry at {location}: {error}") from error
        try:
            self._conn.execute("PRAGMA foreign_keys = ON")
            # Deleted texts are overwritten in the file, not only marked as free space.
            self._conn.execute("PRAGMA secure_delete = ON")
            if location != MEMORY:
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._migrate()
        except BaseException as error:
            self._conn.close()
            if isinstance(error, sqlite3.Error):
                raise RegistryError(f"cannot open paper registry at {location}: {error}") from error
            raise

    # --- Lifecycle ------------------------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def schema_version(self) -> int:
        with self._lock:
            row = self._conn.execute("PRAGMA user_version").fetchone()
        return int(row[0])

    # --- Public API -----------------------------------------------------------------------

    def start_run(self, query: str) -> str:
        """Register a new run and return its ID."""
        run_id = str(uuid.uuid4())
        with self._transaction():
            self._conn.execute(
                "INSERT INTO runs (run_id, started_at, query) VALUES (?, ?, ?)",
                (run_id, self._clock().isoformat(), query),
            )
        return run_id

    def record(self, papers: Iterable[Paper], run_id: str) -> list[RecordResult]:
        """Record papers seen in a run, all in one transaction.

        Pass deduplicated papers (`litsynth.core.dedupe.deduplicate`). A paper matching a stored
        one updates it (merged metadata, new identifiers, ``last_seen_at``); otherwise it is
        inserted as new, first seen in ``run_id``.
        """
        results: list[RecordResult] = []
        with self._transaction():
            if (
                self._conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone()
                is None
            ):
                raise RegistryError(f"unknown run_id: {run_id!r}")
            now = self._clock().isoformat()
            for paper in papers:
                match = self._lookup(paper)
                if match is None:
                    results.append(self._insert(paper, run_id, now))
                else:
                    paper_id, stored = match
                    results.append(self._update(paper_id, merge_papers([stored, paper]), now))
        return results

    def get(self, paper_id: int) -> Paper | None:
        """Return the stored paper, or None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT data_json FROM papers WHERE paper_id = ?", (paper_id,)
            ).fetchone()
        return Paper.model_validate_json(row[0]) if row else None

    def find(self, ids: PaperIds) -> int | None:
        """Return the ``paper_id`` owning any of these identifiers, or None."""
        with self._lock:
            return self._find_by_ids(ids)

    def seen(self, paper: Paper) -> bool:
        """True if this work is already in the registry (by identifier or title rule)."""
        with self._lock:
            return self._lookup(paper) is not None

    def match(self, papers: Iterable[Paper]) -> list[tuple[int, Paper] | None]:
        """The ``paper_id`` and stored version of each paper, or None for one never seen."""
        with self._reading():
            return [self._lookup(paper) for paper in papers]

    def decisions(self, brief_key: str) -> dict[int, StoredDecision]:
        """Decisions saved for a brief, by ``paper_id``, oldest paper first.

        A decision that this version of litsynth cannot read is left out, so the paper is judged
        again.
        """
        with self._reading():
            rows = self._conn.execute(
                "SELECT paper_id, data_json, decision_json, had_abstract, full_text_tried"
                " FROM decisions JOIN papers USING (paper_id)"
                " WHERE brief_key = ? ORDER BY paper_id",
                (brief_key,),
            ).fetchall()
        found: dict[int, StoredDecision] = {}
        for paper_id, paper, decision, had_abstract, tried in rows:
            try:
                found[int(paper_id)] = StoredDecision(
                    paper=Paper.model_validate_json(paper),
                    decision=ScreeningDecision.model_validate_json(decision),
                    had_abstract=bool(had_abstract),
                    full_text_tried=bool(tried),
                )
            except ValidationError as error:
                logger.warning("ignoring the saved decision on paper %s: %s", paper_id, error)
        return found

    def save_decisions(
        self, brief_key: str, run_id: str, decisions: Mapping[int, StoredDecision]
    ) -> None:
        """Save decisions by ``paper_id``, replacing earlier ones for the same brief."""
        with self._transaction():
            self._conn.executemany(
                "INSERT INTO decisions (brief_key, paper_id, first_run_id, decision_json,"
                " had_abstract, full_text_tried) VALUES (?, ?, ?, ?, ?, ?)"
                " ON CONFLICT (brief_key, paper_id) DO UPDATE SET"
                " decision_json = excluded.decision_json, had_abstract = excluded.had_abstract,"
                " full_text_tried = excluded.full_text_tried",
                [
                    (
                        brief_key,
                        paper_id,
                        run_id,
                        stored.decision.model_dump_json(),
                        stored.had_abstract,
                        stored.full_text_tried,
                    )
                    for paper_id, stored in decisions.items()
                ],
            )

    def queries(self, brief_key: str) -> dict[str, tuple[str, ...]]:
        """The queries each search agent ran for a brief, oldest first."""
        with self._reading():
            rows = self._conn.execute(
                "SELECT agent, text FROM queries WHERE brief_key = ? ORDER BY query_id",
                (brief_key,),
            ).fetchall()
        found: dict[str, tuple[str, ...]] = {}
        for agent, text in rows:
            found[agent] = (*found.get(agent, ()), text)
        return found

    def save_queries(
        self, brief_key: str, run_id: str, queries: Mapping[str, Iterable[str]]
    ) -> None:
        """Add the queries each search agent ran for a brief; known ones are kept as they are."""
        with self._transaction():
            self._conn.executemany(
                "INSERT OR IGNORE INTO queries (brief_key, agent, text, first_run_id)"
                " VALUES (?, ?, ?, ?)",
                [
                    (brief_key, agent, text, run_id)
                    for agent, texts in queries.items()
                    for text in texts
                ],
            )

    def texts(self, paper_ids: Iterable[int]) -> dict[int, StoredText]:
        """The saved full texts of these papers, by ``paper_id``.

        A text that this version of litsynth cannot read is left out, so it is fetched again.
        """
        found: dict[int, StoredText] = {}
        with self._reading():
            for paper_id in paper_ids:
                row = self._conn.execute(
                    "SELECT route, text, layout_json FROM texts WHERE paper_id = ?", (paper_id,)
                ).fetchone()
                if row is None:
                    continue
                route, text, layout = row
                try:
                    parsed = ParsedText.model_validate({"text": text, **json.loads(layout)})
                except ValueError as error:
                    logger.warning("ignoring the saved text of paper %s: %s", paper_id, error)
                else:
                    found[paper_id] = StoredText(parsed=parsed, route=route)
        return found

    def save_texts(self, texts: Mapping[int, StoredText]) -> None:
        """Save full texts by ``paper_id``, replacing earlier ones."""
        now = self._clock().isoformat()
        with self._transaction():
            self._conn.executemany(
                "INSERT OR REPLACE INTO texts (paper_id, route, text, layout_json, saved_at)"
                " VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        paper_id,
                        stored.route,
                        stored.parsed.text,
                        stored.parsed.model_dump_json(exclude={"text"}),
                        now,
                    )
                    for paper_id, stored in texts.items()
                ],
            )

    def list_texts(self, route: str | None = None) -> list[TextInfo]:
        """What full texts are saved, by route and title."""
        with self._reading():
            rows = self._conn.execute(
                "SELECT paper_id, data_json, route, length(text), saved_at"
                " FROM texts JOIN papers USING (paper_id) WHERE ? IS NULL OR route = ?",
                (route, route),
            ).fetchall()
        found = [
            TextInfo(
                paper_id=int(paper_id),
                paper=Paper.model_validate_json(paper),
                route=stored_route,
                characters=int(characters),
                saved_at=datetime.fromisoformat(saved_at),
            )
            for paper_id, paper, stored_route, characters, saved_at in rows
        ]
        return sorted(found, key=lambda info: (info.route, info.title.casefold()))

    def delete_texts(self, route: str | None = None) -> int:
        """Delete the saved full texts, of one route or all, and return how many there were."""
        with self._transaction():
            deleted = self._conn.execute(
                "DELETE FROM texts WHERE ? IS NULL OR route = ?", (route, route)
            ).rowcount
        with self._reading():  # the write-ahead log still holds copies until it is emptied
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        return deleted

    def new_in_run(self, run_id: str) -> list[Paper]:
        """Papers first seen in ``run_id``, in the order they were recorded."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT data_json FROM papers WHERE first_run_id = ? ORDER BY paper_id", (run_id,)
            ).fetchall()
        return [Paper.model_validate_json(data) for (data,) in rows]

    # --- Internals ------------------------------------------------------------------------

    @contextmanager
    def _reading(self) -> Iterator[None]:
        with self._lock:
            try:
                yield
            except sqlite3.Error as error:
                raise RegistryError(f"cannot read the paper registry: {error}") from error

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except sqlite3.Error as error:
                self._conn.execute("ROLLBACK")
                raise RegistryError(f"paper registry operation failed: {error}") from error
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _migrate(self) -> None:
        current = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
        if current > SCHEMA_VERSION:
            raise RegistryError(
                f"registry schema version {current} is newer than this litsynth supports "
                f"({SCHEMA_VERSION}); upgrade litsynth"
            )
        for version in range(current, SCHEMA_VERSION):
            # executescript commits first; the script carries its own transaction.
            self._conn.executescript(
                f"BEGIN; {_MIGRATIONS[version]} PRAGMA user_version = {version + 1}; COMMIT;"
            )

    def _find_by_ids(self, ids: PaperIds) -> int | None:
        for id_type, value in ids.items():
            row = self._conn.execute(
                "SELECT paper_id FROM paper_ids WHERE id_type = ? AND id_value = ?",
                (id_type, value),
            ).fetchone()
            if row is not None:
                return int(row[0])
        return None

    def _lookup(self, paper: Paper) -> tuple[int, Paper] | None:
        paper_id = self._find_by_ids(paper.ids)
        if paper_id is not None:
            row = self._conn.execute(
                "SELECT data_json FROM papers WHERE paper_id = ?", (paper_id,)
            ).fetchone()
            return paper_id, Paper.model_validate_json(row[0])
        title = normalize_title(paper.title)
        if not title:
            return None
        rows = self._conn.execute(
            "SELECT paper_id, data_json FROM papers WHERE title_norm = ? ORDER BY paper_id",
            (title,),
        ).fetchall()
        for stored_id, data in rows:
            stored = Paper.model_validate_json(data)
            if is_title_match(stored, paper):
                return int(stored_id), stored
        return None

    def _insert(self, paper: Paper, run_id: str, now: str) -> RecordResult:
        cursor = self._conn.execute(
            "INSERT INTO papers (data_json, title_norm, first_seen_at, last_seen_at, first_run_id)"
            " VALUES (?, ?, ?, ?, ?)",
            (paper.model_dump_json(), normalize_title(paper.title), now, now, run_id),
        )
        paper_id = int(cursor.lastrowid or 0)
        self._add_ids(paper_id, paper.ids)
        return RecordResult(paper_id=paper_id, paper=paper, is_new=True)

    def _update(self, paper_id: int, merged: Paper, now: str) -> RecordResult:
        self._conn.execute(
            "UPDATE papers SET data_json = ?, title_norm = ?, last_seen_at = ? WHERE paper_id = ?",
            (merged.model_dump_json(), normalize_title(merged.title), now, paper_id),
        )
        self._add_ids(paper_id, merged.ids)
        return RecordResult(paper_id=paper_id, paper=merged, is_new=False)

    def _add_ids(self, paper_id: int, ids: PaperIds) -> None:
        # An identifier already owned by another entry stays with it (see ADR 0003).
        self._conn.executemany(
            "INSERT OR IGNORE INTO paper_ids (id_type, id_value, paper_id) VALUES (?, ?, ?)",
            [(id_type, value, paper_id) for id_type, value in ids.items()],
        )
