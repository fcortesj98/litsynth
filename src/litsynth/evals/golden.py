"""Golden sets: a folder with ``brief.yaml`` and ``papers.yaml``, on any topic.

``papers.yaml`` lists papers with a ``relevant`` label that a person fills in with yes or no.
"""

from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from litsynth.core.brief import load_brief
from litsynth.core.errors import GoldenSetError
from litsynth.core.models import Paper, ResearchBrief

BRIEF_FILE = "brief.yaml"
PAPERS_FILE = "papers.yaml"

_HEADER = """\
# Papers to label by hand. For each one, fill in `relevant:` with yes or no:
#   yes = you would want it in a review that answers the question in brief.yaml, even if it is
#         only marginally useful
#   no  = off topic, or not useful for the question
# Judge from the title and abstract, as the screening agent does. `comment` is optional.
"""


class LabelledPaper(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    relevant: bool | None = None
    comment: str | None = None
    paper: Paper


class GoldenSet(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    brief: ResearchBrief
    papers: tuple[LabelledPaper, ...]

    @model_validator(mode="after")
    def _unique_papers(self) -> Self:
        keys = [entry.paper.key for entry in self.papers]
        repeated = sorted({key for key in keys if keys.count(key) > 1})
        if repeated:
            raise ValueError(f"papers listed more than once: {', '.join(repeated)}")
        return self

    @property
    def labels(self) -> dict[str, bool]:
        """Label per paper key; raises `GoldenSetError` if the set is empty or not finished."""
        missing = [entry.paper.title for entry in self.papers if entry.relevant is None]
        if missing or not self.papers:
            shown = "; ".join(title[:60] for title in missing[:3])
            raise GoldenSetError(
                f"golden set {self.name!r}: {len(missing)} of {len(self.papers)} papers have no "
                f"label (yes or no){': ' + shown if shown else ''}"
            )
        return {e.paper.key: e.relevant for e in self.papers if e.relevant is not None}


def load_golden_set(folder: Path) -> GoldenSet:
    path = folder / PAPERS_FILE
    brief = load_brief(folder / BRIEF_FILE)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or []
        return GoldenSet.model_validate({"name": folder.name, "brief": brief, "papers": raw})
    except (OSError, UnicodeDecodeError, yaml.YAMLError, ValidationError) as error:
        raise GoldenSetError(f"invalid golden set {path}: {error}") from error


def check_new(folder: Path) -> None:
    """Raise if ``folder`` already holds a golden set, so labels are never overwritten."""
    path = folder / PAPERS_FILE
    if path.exists():
        raise GoldenSetError(f"{path} already exists; choose another folder to keep its labels")


def save_unlabelled(folder: Path, brief: ResearchBrief, papers: list[Paper]) -> None:
    """Write a new golden set with empty labels; never overwrites existing labels."""
    check_new(folder)
    folder.mkdir(parents=True, exist_ok=True)
    entries = [
        {
            "relevant": None,
            "comment": None,
            "paper": paper.model_dump(mode="json", exclude_defaults=True),
        }
        for paper in papers
    ]
    blocks = [_dump([entry]) for entry in entries]
    (folder / PAPERS_FILE).write_text(_HEADER + "\n" + "\n".join(blocks), encoding="utf-8")
    brief_data = brief.model_dump(mode="json", exclude_defaults=True)
    (folder / BRIEF_FILE).write_text(_dump(brief_data), encoding="utf-8")


def _dump(data: object) -> str:
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=96)
    return text.replace("relevant: null", "relevant:").replace("comment: null", "comment:")
