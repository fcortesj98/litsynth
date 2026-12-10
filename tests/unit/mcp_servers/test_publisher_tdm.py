"""The publisher TDM server through FastMCP's in-memory client; publisher APIs mocked with respx.

All documents are tiny synthetic ones built here: no publisher content is stored.
"""

import io
import runpy
from collections.abc import Mapping

import pytest
import respx
from fastmcp import Client, FastMCP
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import litsynth.mcp_servers.publisher_tdm.server as server_module
from litsynth.core.settings import Settings
from litsynth.mcp_servers.publisher_tdm import build_server, main
from litsynth.mcp_servers.publisher_tdm.publishers import (
    ELSEVIER_URL,
    PUBLISHERS,
    SPRINGER_URL,
    WILEY_URL,
)
from litsynth.mcp_servers.publisher_tdm.text import (
    UnreadableTextError,
    elsevier_to_text,
    jats_to_text,
    pdf_to_text,
)
from litsynth.sources.config import SourceSettings
from litsynth.sources.http import SourceHttp, build_http_client

DOI = "10.5555/tdm.1"
KEY = "secret-key-123"


def pdf(*lines: str) -> bytes:
    writer = PdfWriter()
    for line in lines:
        page = writer.add_blank_page(612, 792)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({line}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


JATS = b"""<?xml version="1.0"?>
<response><records><article xmlns:xlink="http://www.w3.org/1999/xlink">
<front><article-meta><title-group><article-title>Front matter</article-title></title-group>
</article-meta></front>
<body>
  <sec><title>Introduction</title><p> </p>
    <p>Synthetic paragraph with <italic>inline</italic> markup <xref>1</xref>.</p>
    <fig><caption><p>Figure caption left out.</p></caption></fig>
    <sec><title>Nested</title><p>Second   paragraph.</p></sec>
  </sec>
</body>
<back><ref-list><ref>Reference left out.</ref></ref-list></back>
</article></records></response>"""

ELSEVIER = b"""<full-text-retrieval-response xmlns="http://www.elsevier.com/xml/svapi/article/dtd"
  xmlns:ce="http://www.elsevier.com/xml/common/dtd"
  xmlns:xocs="http://www.elsevier.com/xml/xocs/dtd">
<coredata><dc:description xmlns:dc="http://purl.org/dc/elements/1.1/">Abstract</dc:description>
</coredata>
<originalText><xocs:doc><body><ce:sections>
  <ce:section><ce:section-title>Methods</ce:section-title>
    <ce:para>Synthetic Elsevier paragraph.</ce:para>
    <ce:display><ce:table>Table left out.</ce:table></ce:display>
  </ce:section>
</ce:sections></body><ce:bibliography>Refs left out.</ce:bibliography></xocs:doc></originalText>
</full-text-retrieval-response>"""


# --- text conversion


def test_pdf_to_text_joins_pages() -> None:
    assert pdf_to_text(pdf("First page", "Second page")) == "First page\n\nSecond page"


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"<html>login</html>", "not a PDF"),
        (b"%PDF-1.7 truncated", "could not be read"),
        (pdf(""), "holds no text"),
    ],
)
def test_pdf_to_text_failures(data: bytes, message: str) -> None:
    with pytest.raises(UnreadableTextError, match=message):
        pdf_to_text(data)


def test_jats_to_text_keeps_body_titles_and_paragraphs() -> None:
    assert jats_to_text(JATS) == (
        "Introduction\n\nSynthetic paragraph with inline markup 1.\n\nNested\n\nSecond paragraph."
    )


@pytest.mark.parametrize(
    ("xml", "message"),
    [
        ("<article><front/></article>", "no article body"),
        ("<article><body><fig/></body></article>", "holds no text"),
        ("<article><body>", "invalid XML"),
    ],
)
def test_jats_to_text_failures(xml: str, message: str) -> None:
    with pytest.raises(UnreadableTextError, match=message):
        jats_to_text(xml)


def test_elsevier_to_text_keeps_sections() -> None:
    assert elsevier_to_text(ELSEVIER) == "Methods\n\nSynthetic Elsevier paragraph."


def test_elsevier_raw_text_fallback() -> None:
    xml = "<r><originalText><doc><rawtext> Raw   text </rawtext></doc></originalText></r>"
    assert elsevier_to_text(xml) == "Raw text"


@pytest.mark.parametrize(
    ("xml", "message"),
    [
        ("<r><coredata>abstract</coredata></r>", "abstract only: not entitled"),
        ("<r><originalText><doc/></originalText></r>", "holds no text"),
    ],
)
def test_elsevier_to_text_failures(xml: str, message: str) -> None:
    with pytest.raises(UnreadableTextError, match=message):
        elsevier_to_text(xml)


# --- the server


async def no_sleep(seconds: float) -> None:
    return None


def server_for(name: str, keys: Mapping[str, str]) -> FastMCP:
    limits = SourceSettings(rate_per_second=50, max_retries=1)
    http = SourceHttp(
        f"{name}_tdm",
        build_http_client(Settings(_env_file=None)),
        limits,
        sleep=no_sleep,
        jitter=lambda: 0.0,
    )
    return build_server(PUBLISHERS[name], http, keys)


async def fetch(server: FastMCP, doi: str = DOI) -> tuple[bool, str]:
    async with Client(server) as client:
        result = await client.call_tool("fetch_fulltext", {"doi": doi}, raise_on_error=False)
    text = result.content[0].text  # type: ignore[union-attr]
    return result.is_error, text


@respx.mock
async def test_wiley_returns_pdf_text() -> None:
    route = respx.get(WILEY_URL + "10.5555%2Ftdm.1").respond(200, content=pdf("Wiley text"))
    assert await fetch(server_for("wiley", {"WILEY_TDM_TOKEN": KEY}), f" {DOI} ") == (
        False,
        "Wiley text",
    )
    request = route.calls.last.request
    assert request.headers["Wiley-TDM-Client-Token"] == KEY
    assert request.headers["Accept"] == "application/pdf"
    assert "litsynth/" in request.headers["User-Agent"]


@respx.mock
async def test_wiley_refusal_and_unreadable_answer() -> None:
    respx.get(WILEY_URL + "10.5555%2Ftdm.1").respond(403, text="forbidden")
    respx.get(WILEY_URL + "10.5555%2Ftdm.2").respond(200, text="<html>not a pdf</html>")
    server = server_for("wiley", {"WILEY_TDM_TOKEN": KEY})
    assert await fetch(server) == (
        True,
        "HTTP 403: access refused; if this source uses an API key, check it in .env",
    )
    assert await fetch(server, "10.5555/tdm.2") == (True, "the response is not a PDF")


@respx.mock
async def test_elsevier_sends_key_and_institution_token() -> None:
    route = respx.get(ELSEVIER_URL + DOI).respond(200, content=ELSEVIER)
    keys = {"ELSEVIER_API_KEY": KEY, "ELSEVIER_INSTTOKEN": "inst-456"}
    assert await fetch(server_for("elsevier", keys)) == (
        False,
        "Methods\n\nSynthetic Elsevier paragraph.",
    )
    request = route.calls.last.request
    assert request.headers["X-ELS-APIKey"] == KEY
    assert request.headers["X-ELS-Insttoken"] == "inst-456"
    assert request.headers["Accept"] == "text/xml"


@respx.mock
async def test_elsevier_without_institution_token_and_not_entitled() -> None:
    route = respx.get(ELSEVIER_URL + DOI).respond(200, text="<r><coredata/></r>")
    is_error, text = await fetch(server_for("elsevier", {"ELSEVIER_API_KEY": KEY}))
    assert (is_error, text) == (
        True,
        "abstract only: not entitled to the full text of this article",
    )
    assert "X-ELS-Insttoken" not in route.calls.last.request.headers


@respx.mock
async def test_springer_open_access_jats() -> None:
    route = respx.get(SPRINGER_URL).respond(200, content=JATS)
    is_error, text = await fetch(server_for("springer", {"SPRINGER_NATURE_API_KEY": KEY}))
    assert not is_error
    assert text.startswith("Introduction")
    assert route.calls.last.request.url.params["q"] == f"doi:{DOI}"
    assert route.calls.last.request.url.params["api_key"] == KEY


@respx.mock
async def test_springer_not_open_access_and_key_redacted() -> None:
    respx.get(SPRINGER_URL, params={"q": f"doi:{DOI}"}).respond(
        200, text="<response><records/></response>"
    )
    respx.get(SPRINGER_URL, params={"q": "doi:10.5555/bad"}).respond(
        400, text=f"Invalid api_key {KEY}"
    )
    server = server_for("springer", {"SPRINGER_NATURE_API_KEY": KEY})
    assert await fetch(server) == (True, "not open access in the Springer Nature API")
    is_error, text = await fetch(server, "10.5555/bad")
    assert is_error
    assert KEY not in text
    assert text == "HTTP 400: Invalid api_key ***"


async def test_missing_key_is_reported() -> None:
    assert await fetch(server_for("wiley", {})) == (True, "WILEY_TDM_TOKEN is not set")


# --- the command


def test_main_starts_the_chosen_publisher(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[tuple[str, bool | None]] = []

    def run(self: FastMCP, show_banner: bool | None = None) -> None:
        started.append((self.name, show_banner))

    built: list[Mapping[str, str]] = []
    real_build = server_module.build_server

    def build(publisher: object, http: SourceHttp, keys: Mapping[str, str]) -> FastMCP:
        built.append(keys)
        assert http.settings.rate_per_second == 2.0
        assert "mailto:me@example.org" in http.client.headers["User-Agent"]
        return real_build(publisher, http, keys)  # type: ignore[arg-type]

    monkeypatch.setattr(FastMCP, "run", run)
    monkeypatch.setattr(server_module, "build_server", build)
    environ = {
        "ELSEVIER_API_KEY": KEY,
        "ELSEVIER_INSTTOKEN": "",
        "WILEY_TDM_TOKEN": "not passed on",
        "LITSYNTH_CONTACT_EMAIL": "me@example.org",
    }
    main(["elsevier"], environ)
    assert started == [("litsynth-tdm-elsevier", False)]
    assert built == [{"ELSEVIER_API_KEY": KEY}]


def test_main_rejects_unknown_publishers() -> None:
    with pytest.raises(SystemExit):
        main(["sci-hub"], {})


def test_module_runs_main(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["litsynth-tdm", "--help"])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_module("litsynth.mcp_servers.publisher_tdm", run_name="__main__")
    assert stopped.value.code == 0
