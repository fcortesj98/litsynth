"""The publisher TDM APIs: where each one is, which key it needs and how fast it may be called.

Keys travel in headers, except Springer Nature's, which its API takes only as a query
parameter; `SourceHttp` never puts URLs in its errors, so the key does not leak into messages.
"""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from urllib.parse import quote

from litsynth.mcp_servers.publisher_tdm.text import (
    UnreadableTextError,
    elsevier_to_text,
    jats_to_text,
    pdf_to_text,
)
from litsynth.sources.http import SourceHttp

WILEY_URL = "https://api.wiley.com/onlinelibrary/tdm/v1/articles/"
ELSEVIER_URL = "https://api.elsevier.com/content/article/doi/"
SPRINGER_URL = "https://api.springernature.com/openaccess/jats"

Fetch = Callable[[SourceHttp, str, Mapping[str, str]], Awaitable[str]]


@dataclass(frozen=True)
class Publisher:
    name: str
    #: Variables read from the environment; the first is required.
    keys: tuple[str, ...]
    #: Most requests per second allowed by the publisher's TDM terms.
    rate_per_second: float
    fetch: Fetch


async def _wiley(http: SourceHttp, doi: str, keys: Mapping[str, str]) -> str:
    response = await http.request(
        "GET",
        WILEY_URL + quote(doi, safe=""),
        headers={"Wiley-TDM-Client-Token": keys["WILEY_TDM_TOKEN"], "Accept": "application/pdf"},
    )
    return pdf_to_text(response.content)


async def _elsevier(http: SourceHttp, doi: str, keys: Mapping[str, str]) -> str:
    headers = {"X-ELS-APIKey": keys["ELSEVIER_API_KEY"], "Accept": "text/xml"}
    if token := keys.get("ELSEVIER_INSTTOKEN"):
        headers["X-ELS-Insttoken"] = token
    response = await http.request("GET", ELSEVIER_URL + quote(doi, safe="/"), headers=headers)
    return elsevier_to_text(response.content)


async def _springer(http: SourceHttp, doi: str, keys: Mapping[str, str]) -> str:
    response = await http.request(
        "GET",
        SPRINGER_URL,
        params={"q": f"doi:{doi}", "api_key": keys["SPRINGER_NATURE_API_KEY"]},
    )
    if b"<article" not in response.content:
        raise UnreadableTextError("not open access in the Springer Nature API")
    return jats_to_text(response.content)


PUBLISHERS: dict[str, Publisher] = {
    # Wiley TDM terms: at most 3 requests per second and 60 per 10 minutes.
    "wiley": Publisher("wiley", ("WILEY_TDM_TOKEN",), 0.1, _wiley),
    "elsevier": Publisher("elsevier", ("ELSEVIER_API_KEY", "ELSEVIER_INSTTOKEN"), 2.0, _elsevier),
    "springer": Publisher("springer", ("SPRINGER_NATURE_API_KEY",), 1.0, _springer),
}
