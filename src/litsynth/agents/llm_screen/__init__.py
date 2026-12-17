"""The ``llm_screen`` agent: the 0-5 screening method, scored by an LLM batch by batch."""

from litsynth.agents.llm_screen.agent import LlmScreen
from litsynth.agents.llm_screen.prompt import SYSTEM_PROMPT

__all__ = ["SYSTEM_PROMPT", "LlmScreen"]
