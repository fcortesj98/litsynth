"""Tools that litsynth never calls, whatever ``config/sources.yaml`` says.

Some MCP servers bundle routes to unauthorized copies of papers (Sci-Hub, LibGen, Anna's
Archive, Z-Library) or tools that scrape sites whose terms forbid automated queries (Google
Scholar). This deny-list is applied when the config is loaded and again before every call, and
configuration cannot turn it off.
"""

import re

from litsynth.core.errors import SourceConfigError

_DENIED = re.compile(
    r"sci[-_ ]?hub|lib[-_ ]?gen|anna'?s?[-_ ]*archive|z[-_ ]?lib"
    r"|^download_with_fallback$|^search_google_scholar$",
    re.IGNORECASE,
)


def is_denied(tool: str) -> bool:
    """True if ``tool`` names an unauthorized full-text route or a scraping tool."""
    return _DENIED.search(tool) is not None


def check_tool(tool: str) -> None:
    """Raise `SourceConfigError` if ``tool`` is denied."""
    if is_denied(tool):
        raise SourceConfigError(
            f"tool {tool!r} is an unauthorized full-text route or a scraping tool and is "
            "never called"
        )
