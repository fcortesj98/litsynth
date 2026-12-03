"""Message construction that keeps provider prompt caching effective.

Providers cache the longest stable prefix of a request. Putting the agent's fixed system prompt
first, and everything that varies (the paper, the query) after it, lets every call after the
first reuse that cached prefix. See ``docs/adr/0006-cost-tracking-and-budget-cap.md``.
"""

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage


def build_messages(system: str, *user_parts: str) -> list[BaseMessage]:
    """``[SystemMessage(system), HumanMessage(parts joined by blank lines)]``.

    ``system`` must be the agent's stable instructions: keep run-specific values out of it.
    """
    if not system.strip():
        raise ValueError("system prompt must not be empty")
    parts = [part for part in user_parts if part.strip()]
    if not parts:
        raise ValueError("at least one non-empty user part is required")
    return [SystemMessage(content=system), HumanMessage(content="\n\n".join(parts))]
