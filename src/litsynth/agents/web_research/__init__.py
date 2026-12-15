"""The ``web_research`` agent: LLM-written queries on the web sources, for grey literature."""

from litsynth.agents.web_research.agent import SYSTEM_PROMPT, WebResearch

__all__ = ["SYSTEM_PROMPT", "WebResearch"]
