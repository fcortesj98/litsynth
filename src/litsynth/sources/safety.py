"""Tools that litsynth never calls and sites it never returns, whatever the config says.

Some MCP servers bundle routes to unauthorized copies of papers (Sci-Hub, LibGen, Anna's
Archive, Z-Library) or tools that scrape sites whose terms forbid automated queries (Google
Scholar). This deny-list is applied when the config is loaded and again before every call, and
configuration cannot turn it off. Search results that link to the same shadow libraries are
dropped too (`is_denied_url`), since web search can return them.
"""

import re
from urllib.parse import urlsplit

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


#: Hosts of shadow libraries and their mirrors, matched on any part of the host name.
_DENIED_HOST = re.compile(
    r"(?:^|[.-])(?:sci[-]?hub|scihub|lib[-]?gen|libgen|z[-]?lib(?:rary)?|zlibrary|1lib|"
    r"annas[-]?archive|booksc|b-ok|library\.lol|libstc)(?:[.-]|$)",
    re.IGNORECASE,
)


def is_denied_url(url: str | None) -> bool:
    """True if ``url`` points to a shadow library (Sci-Hub, LibGen, Z-Library, Anna's Archive)."""
    if not url:
        return False
    host = urlsplit(url if "//" in url else f"//{url}").hostname or ""
    return _DENIED_HOST.search(host) is not None
