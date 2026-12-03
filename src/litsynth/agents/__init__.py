"""Agent framework: the agent contract, its base class and the plug-in registry.

See ``docs/adr/0004-agent-contract-and-plugins.md``.
"""

from litsynth.agents.base import Agent, AgentDeps, BaseAgent
from litsynth.agents.registry import ENTRY_POINT_GROUP, AgentRegistry, AgentsConfig

__all__ = [
    "ENTRY_POINT_GROUP",
    "Agent",
    "AgentDeps",
    "AgentRegistry",
    "AgentsConfig",
    "BaseAgent",
]
