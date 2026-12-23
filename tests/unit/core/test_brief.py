"""Loading the research brief from YAML."""

import codecs
from datetime import date
from pathlib import Path

import pytest

from litsynth.core.brief import build_brief, load_brief
from litsynth.core.errors import BriefError
from litsynth.core.models import ResearchBrief

EXAMPLE = Path(__file__).parents[3] / "config" / "brief.example.yaml"


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "brief.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_shipped_example_is_valid() -> None:
    brief = load_brief(EXAMPLE)
    assert brief.domain == "industrial maintenance"
    assert brief.since == date(2023, 1, 1)
    assert brief.inclusion
    assert brief.exclusion


def test_only_the_question_is_required(tmp_path: Path) -> None:
    path = write(tmp_path, "question: Qu'est-ce qu'un jumeau numérique ?")
    assert load_brief(path) == ResearchBrief(question="Qu'est-ce qu'un jumeau numérique ?")


def test_overrides_replace_fields(tmp_path: Path) -> None:
    path = write(tmp_path, "question: q\nsubject: old\ndomain: kept\nexclusion: [a, b]\n")
    brief = load_brief(path, {"subject": "new", "exclusion": ["c"]})
    assert (brief.subject, brief.domain, brief.exclusion) == ("new", "kept", ("c",))


def test_byte_order_mark_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "brief.yaml"
    path.write_bytes(codecs.BOM_UTF8 + b"question: q\n")
    assert load_brief(path).question == "q"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "question: Field required"),
        ("subject: s", "question: Field required"),
        ("question: q\nsubjects: s", "subjects: Extra inputs"),
        ("question: q\nsince: soon", "since: "),
        ("- question", "expected fields"),
        ("question: [q", "cannot read the brief"),
    ],
)
def test_invalid_files(tmp_path: Path, text: str, message: str) -> None:
    path = write(tmp_path, text)
    with pytest.raises(BriefError, match=message) as caught:
        load_brief(path)
    assert str(path) in str(caught.value)


def test_unreadable_files(tmp_path: Path) -> None:
    with pytest.raises(BriefError, match="cannot read the brief"):
        load_brief(tmp_path / "missing.yaml")
    path = tmp_path / "ansi.yaml"
    path.write_bytes("question: numérique".encode("cp1252"))
    with pytest.raises(BriefError, match="save the file as UTF-8"):
        load_brief(path)


def test_build_brief_names_the_origin() -> None:
    with pytest.raises(BriefError, match="invalid brief in the command line: question"):
        build_brief({"question": " "}, origin="the command line")
