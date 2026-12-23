"""Puts a `ParsedText` together piece by piece, keeping track of every position."""

from dataclasses import dataclass

from litsynth.core.models import ParsedText, Section, SectionKind
from litsynth.parsing.headings import kind_of


@dataclass
class _Open:
    """A section being written."""

    title: str | None
    kind: SectionKind
    level: int
    start: int


class TextBuilder:
    def __init__(self) -> None:
        self._parts: list[str] = []
        self._length = 0
        self._sections: list[Section] = []
        self._open: _Open | None = None
        #: Kinds of the sections the current one is inside, with their levels.
        self._parents: list[tuple[int, SectionKind]] = []
        self._page_starts: list[int] = []
        #: Pages begun since the last text; they start where the next text does.
        self._new_pages = 0

    def page(self, number: int) -> None:
        """What follows is on page ``number``; skipped pages count as empty."""
        missing = number - len(self._page_starts) - self._new_pages
        self._new_pages += max(missing, 0)

    def heading(self, title: str, level: int) -> None:
        """Starts a section. An unrecognized subsection takes the kind of its parent."""
        kind = kind_of(title)
        self._parents = [(lvl, k) for lvl, k in self._parents if lvl < level]
        if kind == "other" and self._parents:
            kind = self._parents[-1][1]
        self._parents.append((level, kind))
        end = self._length
        start = self._write(title, "\n\n")
        self._close(end)
        self._open = _Open(title, kind, level, start)

    def text(self, piece: str, *, new_paragraph: bool = True) -> None:
        """Adds a paragraph, or continues the last one."""
        after_heading = self._open is not None and self._length == self._open.start + len(
            self._open.title or ""
        )
        start = self._write(piece, "\n\n" if new_paragraph or after_heading else " ")
        if self._open is None:
            self._open = _Open(None, "other", 1, start)

    def build(self) -> ParsedText | None:
        """The finished text, or ``None`` if nothing was written."""
        if not self._length:
            return None
        self._close(self._length)
        starts = (*self._page_starts, *[self._length] * self._new_pages)
        return ParsedText(
            text="".join(self._parts), sections=tuple(self._sections), page_starts=starts
        )

    def _write(self, piece: str, separator: str) -> int:
        """Appends ``piece`` and returns where it starts."""
        if self._length:
            self._parts.append(separator)
            self._length += len(separator)
        start = self._length
        self._page_starts += [start] * self._new_pages
        self._new_pages = 0
        self._parts.append(piece)
        self._length += len(piece)
        return start

    def _close(self, end: int) -> None:
        if self._open is not None:
            o = self._open
            self._sections.append(
                Section(title=o.title, kind=o.kind, level=o.level, start=o.start, end=end)
            )
            self._open = None
