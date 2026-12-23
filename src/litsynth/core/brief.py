"""The research brief from a YAML file, so a topic is configuration rather than options.

The file has the fields of `ResearchBrief`; only ``question`` is required. See
``config/brief.example.yaml``.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from litsynth.core.errors import BriefError
from litsynth.core.models import ResearchBrief


def _problems(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in item['loc']) or 'brief'}: {item['msg']}"
        for item in error.errors()
    )


def build_brief(values: Mapping[str, Any], *, origin: str) -> ResearchBrief:
    """The brief for ``values``; ``origin`` says in errors where they come from."""
    try:
        return ResearchBrief.model_validate(dict(values))
    except ValidationError as error:
        raise BriefError(f"invalid brief in {origin}: {_problems(error)}") from error


def load_brief(path: Path, overrides: Mapping[str, Any] | None = None) -> ResearchBrief:
    """The brief in ``path``, with the fields in ``overrides`` replaced."""
    try:
        # utf-8-sig: Windows editors may start the file with a byte order mark.
        raw = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except UnicodeDecodeError as error:
        raise BriefError(f"cannot read the brief {path}: save the file as UTF-8") from error
    except (OSError, yaml.YAMLError) as error:
        raise BriefError(f"cannot read the brief {path}: {error}") from error
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise BriefError(f"invalid brief in {path}: expected fields such as `question: ...`")
    return build_brief({**raw, **(overrides or {})}, origin=str(path))
