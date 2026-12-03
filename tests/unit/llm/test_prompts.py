import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from litsynth.llm.prompts import build_messages


def test_system_prompt_comes_first() -> None:
    messages = build_messages("You screen papers.", "Criteria: X", "", "Abstract: Y")
    assert messages == [
        SystemMessage(content="You screen papers."),
        HumanMessage(content="Criteria: X\n\nAbstract: Y"),
    ]


@pytest.mark.parametrize(
    ("system", "parts"),
    [("  ", ("text",)), ("system", ()), ("system", ("", " \n"))],
)
def test_rejects_empty_prompts(system: str, parts: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match=r"empty|required"):
        build_messages(system, *parts)
