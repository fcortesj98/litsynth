"""Finds section titles among the lines of a document, and tells what kind each section is.

A line is a title if it matches an entry of the PDF's outline, if it is a usual title on its own
("Conclusions"), or if it is numbered and belongs to the document's numbering. Numbered lists
look the same line by line, so the numbering is chosen over the whole document: the best chain
in which each number can follow the one before ("2.1" after "2", "3" after "2.4").
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from litsynth.core.models import SectionKind

Number = tuple[int, ...]

_KINDS: tuple[tuple[SectionKind, str], ...] = (
    ("references", r"references|bibliography|literature cited|works cited|reference list"),
    (
        "acknowledgements",
        r"acknowledge?ments?|funding|(author|credit) .*(contributions?|statement)"
        r"|(conflicts? of|competing) interests?|declarations?\b.*|data availability.*"
        r"|disclosure.*|ethic.*",
    ),
    ("appendix", r"appendi(x|ces)\b.*|supplementary .*|supporting information.*"),
    ("abstract", r"abstract|summary|highlights"),
    ("introduction", r"introduction\b.*|motivation"),
    ("conclusion", r"(.* )?conclusions?\b.*|concluding remarks.*|(future )?outlook"),
    ("discussion", r"(general )?discussions?\b.*|limitations.*"),
    ("results", r"(.* )?results\b.*|findings|(numerical |experimental )?evaluation"),
    (
        "background",
        r"(.* )?background\b.*|related works?|(literature|theoretical) .*|state.of.the.art\b.*"
        r"|preliminaries|theory",
    ),
    (
        "methods",
        r"(materials? and )?methods?\b.*|methodolog.*|(proposed|experimental) .*|experiments?"
        r"|.* (method|methodology|approach)",
    ),
)
_KIND_PATTERNS = tuple((kind, re.compile(pattern, re.IGNORECASE)) for kind, pattern in _KINDS)

#: Titles taken as headings without a number or an outline entry.
_USUAL = re.compile(
    r"abstract|summary|highlights|introduction|background|related works?|literature review"
    r"|(materials? and )?methods|methodology|theory|experimental( section)?"
    r"|results( and discussions?)?|discussions?|conclusions?|concluding remarks"
    r"|(summary|discussion) and conclusions?|conclusions? and (future works?|outlook)"
    r"|acknowledge?ments?|funding|references|bibliography|literature cited"
    r"|(author|credit) .{0,20}contributions?( statement)?|data availability( statement)?"
    r"|(declaration of )?(conflicts? of|competing) interests?"
    r"|appendi(x|ces)( [A-Z0-9]{1,2}\b.{0,80})?|supplementary (materials?|information)",
    re.IGNORECASE,
)
_NUMBERED = re.compile(r"(\d{1,2}(?:\.\d{1,2}){0,3})(?:\.\s*|\s*\|\s*|\s+)(?=[^\W\d_])(.{3,})")
_ROMAN = re.compile(r"([IVX]{1,5})\.\s+(?=[^\W\d_])(.{3,})")
_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10}
#: An item of a numbered list, whatever its text.
_LIST_NUMBER = re.compile(r"\(?(\d{1,2})[.):]?(\s|$)")
#: A line of a table of contents: dots or a page number at the end.
_CONTENTS_LINE = re.compile(r"\.{3,}|(\. ){3,}|\s\d{1,3}$")
#: "Abstract" at the start of its own paragraph ("Abstract: We study ...").
_RUN_IN_ABSTRACT = re.compile(r"(abstract|summary)\s*[.:\u2013\u2014-]\s*(?=\w)", re.IGNORECASE)
#: A title followed by its text on the same line ("2.1 Data. We use ...").
_RUN_IN_TITLE = re.compile(r"(.+?[^\W\d_]{2}\.)\s+(?=[A-Z])")
#: A numbered title cut at the end of its line.
_CUT = re.compile(r"(\b(and|or|of|for|the|in|on|to|with|a|an|by|from|using|via)|[,:&-])$", re.I)
_REFERENCE_ENTRY = re.compile(r"[.,;]|\d{4}")
MAX_TITLE_WORDS = 16
#: Share of the usual line length from which a line counts as full.
_FULL_LINE = 0.8
#: Lines an outline title may be spread over.
_MAX_TITLE_LINES = 3
#: Two consecutive numbers this many lines apart or fewer are a list, not two sections.
_LIST_GAP = 3
#: Titles this many lines apart or fewer, `_CONTENTS_RUN` in a row, are a table of contents.
_CONTENTS_GAP = 2
_CONTENTS_RUN = 6


@dataclass(frozen=True)
class Heading:
    title: str
    level: int
    #: Lines it takes.
    lines: int = 1
    number: Number | None = None
    #: Text of the same line that belongs to the section, not to its title.
    rest: str = ""


def kind_of(title: str) -> SectionKind:
    """The kind of section ``title`` announces, its number ignored."""
    bare = strip_number(title).rstrip(".: ")
    return next((kind for kind, p in _KIND_PATTERNS if p.fullmatch(bare)), "other")


def strip_number(title: str) -> str:
    return _split_number(title)[1]


def title_key(title: str) -> str:
    """Letters and digits only: spacing and case differ between an outline and the page."""
    return "".join(c for c in strip_number(title.strip()).casefold() if c.isalnum())


def find_headings(
    lines: Sequence[str], outline: Mapping[str, int] | None = None, width: float = 0
) -> dict[int, Heading]:
    """The headings among ``lines``, by the position of their first line.

    ``outline`` gives the level of each title of the PDF's outline, by `title_key`; ``width`` is
    the usual length of a line, which tells a title from the start of a sentence.
    """
    listed = _list_items(lines)
    certain: dict[int, Heading] = {}
    numbered: dict[int, Heading] = {}
    in_references = False
    for i, line in enumerate(lines):
        window = lines[i : i + _MAX_TITLE_LINES]
        if heading := _from_outline(window, outline or {}) or _usual(line):
            certain[i] = heading
        elif i not in listed and (heading := _numbered(window, width)):
            if in_references and _REFERENCE_ENTRY.search(strip_number(heading.title)):
                continue  # "8. Author, A. Title. 2020"
            numbered[i] = heading
        in_references |= heading is not None and kind_of(heading.title) == "references"
    entries = {i for i, line in enumerate(lines) if _CONTENTS_LINE.search(line)}
    contents = _contents(sorted(entries | certain.keys() | numbered.keys()))
    certain = _once({i: h for i, h in certain.items() if i not in contents}, outline or {})
    numbered = {i: h for i, h in numbered.items() if i not in contents}
    found = certain | _best_numbering(certain, numbered)
    return dict(sorted(found.items()))


# --- candidates


def _from_outline(lines: Sequence[str], outline: Mapping[str, int]) -> Heading | None:
    if not outline or not lines[0][0].isalnum():
        return None
    joined = ""
    for count, line in enumerate(lines, start=1):
        joined = f"{joined} {line}".strip()
        level = outline.get(title_key(joined))
        if level is not None:
            number, _ = _split_number(joined)
            return Heading(joined, len(number) if number else level, count, number)
    return None


def _usual(line: str) -> Heading | None:
    if _USUAL.fullmatch(line.rstrip(".:")) and line[0].isupper():
        return Heading(line.rstrip(".:"), 1)
    if (run_in := _RUN_IN_ABSTRACT.match(line)) and line[0].isupper():
        return Heading(run_in[1], 1, rest=line[run_in.end() :])
    return None


def _numbered(lines: Sequence[str], width: float) -> Heading | None:
    line, following = lines[0], lines[1] if len(lines) > 1 else ""
    number, title = _split_number(line)
    if number is None:
        return None
    if len(number) > 1 and (run_in := _RUN_IN_TITLE.match(title)):
        if not _is_title(run_in[1].rstrip(".")):
            return None
        rest = title[run_in.end() :]
        return Heading(line[: len(line) - len(rest)].rstrip(), len(number), 1, number, rest)
    if following[:1].islower() and len(line) >= _FULL_LINE * width:
        return None  # the first line of a sentence
    if not _is_title(title.rstrip(".")):
        return None
    wrapped = _CUT.search(title) or (title.isupper() and following.isupper())
    if wrapped and following and _is_title(f"{title} {following}"):
        return Heading(f"{line} {following}", len(number), 2, number)
    return Heading(line, len(number), 1, number)


def _split_number(line: str) -> tuple[Number | None, str]:
    if match := _NUMBERED.fullmatch(line):
        return tuple(int(n) for n in match[1].split(".")), match[2]
    if match := _ROMAN.fullmatch(line):
        values = [_ROMAN_VALUES[c] for c in match[1]]
        return (sum(-v if v < max(values[i:]) else v for i, v in enumerate(values)),), match[2]
    return None, line


def _is_title(text: str) -> bool:
    letters = sum(c.isalpha() or c.isspace() for c in text)
    return (
        len(text.split()) <= MAX_TITLE_WORDS
        and text[0].isupper()
        and text[-1] not in ".;"
        and not _CONTENTS_LINE.search(text)
        and letters >= 0.8 * len(text)
        and "=" not in text
    )


# --- choosing among the candidates


def _list_items(lines: Sequence[str]) -> set[int]:
    """Lines numbered one after the other within a few lines: a list or an algorithm.

    A usual title ("3 Methods") is not one of them, unless it comes again later: then the lines
    are a table of contents.
    """
    numbers = {i: int(m[1]) for i, line in enumerate(lines) if (m := _LIST_NUMBER.match(line))}
    items: set[int] = set()
    for i, number in numbers.items():
        for j in range(i + 1, i + 1 + _LIST_GAP):
            if numbers.get(j) in (number + 1, number + 2):
                items |= {i, j}
    return {
        i
        for i in items
        if not _USUAL.fullmatch(strip_number(lines[i])) or lines[i] in lines[i + 1 :]
    }


def _contents(entries: Sequence[int]) -> set[int]:
    """The lines of a table of contents, whose entries look like titles but are not."""
    found: set[int] = set()
    run: list[int] = []
    for i in entries:
        if run and i - run[-1] > _CONTENTS_GAP:
            run = []
        run.append(i)
        if len(run) >= _CONTENTS_RUN:
            found.update(range(run[0], i + 1))
    return found


def _once(headings: Mapping[int, Heading], outline: Mapping[str, int]) -> dict[int, Heading]:
    """``headings`` with each outline title, number included, kept where it first appears."""
    kept: dict[int, Heading] = {}
    seen: set[tuple[Number | None, str]] = set()
    for i, heading in headings.items():
        key = title_key(heading.title)
        if key not in outline or (heading.number, key) not in seen:
            kept[i] = heading
        seen.add((heading.number, key))
    return kept


def _best_numbering(
    certain: Mapping[int, Heading], numbered: Mapping[int, Heading]
) -> dict[int, Heading]:
    """The headings of ``numbered`` in the chain with the highest total weight.

    Numbered titles of the outline are part of the chain too, and weigh more.
    """
    candidates = sorted({**numbered, **{i: h for i, h in certain.items() if h.number}}.items())
    best: list[tuple[float, int | None]] = []  # weight of the best chain ending here, and its link
    for n, (i, heading) in enumerate(candidates):
        number = heading.number or ()
        # A chain that does not start at the first sections is only worth it if it is long.
        options: list[tuple[float, int | None]] = [(0.0 if _follows((), number) else -1.0, None)]
        options += [
            (best[p][0], p) for p in range(n) if _follows(candidates[p][1].number or (), number)
        ]
        weight, link = max(options, key=lambda option: option[0])
        best.append((weight + _weight(heading, in_outline=i in certain), link))
    chain: dict[int, Heading] = {}
    ends = [n for n, (weight, _) in enumerate(best) if weight > 0]
    position = max(ends, key=lambda n: best[n][0], default=None)
    while position is not None:
        i, heading = candidates[position]
        if i in numbered:
            chain[i] = heading
        position = best[position][1]
    return chain


def _weight(heading: Heading, *, in_outline: bool) -> float:
    if in_outline:
        return 5.0
    return 1.0 + 0.5 * (kind_of(heading.title) != "other") - 0.5 * ("," in heading.title)


def _follows(last: Number, new: Number) -> bool:
    """Whether ``new`` can come after ``last``, with at most one title missed at each level."""
    if not last:
        return new[0] <= 2 and all(1 <= n <= 2 for n in new)
    for depth, value in enumerate(new):
        previous = last[depth] if depth < len(last) else 0
        if value != previous:
            return value - previous in (1, 2) and all(1 <= n <= 2 for n in new[depth + 1 :])
    return False
