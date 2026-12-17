"""Reading JSON answers from chat models.

Agents ask for JSON in the prompt rather than through tool calls, so they work the same on any
OpenAI-compatible endpoint, on Ollama and with fake chat models. Models often wrap the JSON in a
code fence or add a sentence around it; `json_object` tolerates both.
"""

import json
import re
from typing import Any

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def json_object(content: str) -> Any:
    """The JSON object in ``content``; raises `ValueError` if there is none or it is invalid."""
    text = _FENCE.sub("", content.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object in the answer")
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON ({error})") from error
