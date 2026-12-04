import logging

import pytest

from litsynth.core.ids import normalize_doi
from litsynth.core.models import Paper
from litsynth.sources.clients._mapping import clean_text, first, identifier, parse_records
from litsynth.sources.http import RedactSecrets, redact


def test_identifier_ignores_missing_and_malformed_values() -> None:
    assert identifier(normalize_doi, "https://doi.org/10.1000/XYZ") == "10.1000/xyz"
    assert identifier(normalize_doi, "not a doi") is None
    assert identifier(normalize_doi, "  ") is None
    assert identifier(normalize_doi, 42) is None


def test_clean_text_strips_markup_and_entities() -> None:
    assert clean_text("<jats:p>A &amp; B\n  <i>study</i></jats:p>") == "A & B study"
    assert clean_text("<p> </p>") is None
    assert clean_text(None) is None


def test_first() -> None:
    assert first(["a", "b"]) == "a"
    assert first([]) is None
    assert first("a") == "a"


def test_parse_records_skips_bad_records(caplog: pytest.LogCaptureFixture) -> None:
    def parse(record: object) -> Paper | None:
        if record == {"skip": True}:
            return None
        return Paper.model_validate(record)

    records = [{"title": "Kept"}, {"title": ""}, "text", {"skip": True}]
    with caplog.at_level(logging.WARNING):
        papers = parse_records("example", records, parse)
    assert [p.title for p in papers] == ["Kept"]
    assert "could not be parsed" in caplog.text
    assert "not an object" in caplog.text


def test_redact_hides_key_parameters() -> None:
    url = "https://api.example.org/works?search=rag&api_key=s3cret&token=t0k&per-page=5"
    assert (
        redact(url) == "https://api.example.org/works?search=rag&api_key=***&token=***&per-page=5"
    )


def test_redact_filter_rewrites_httpx_records() -> None:
    record = logging.LogRecord(
        "httpx",
        logging.INFO,
        __file__,
        1,
        'HTTP Request: GET %s "%s"',
        ("x?api_key=abc", "200"),
        None,
    )
    assert RedactSecrets().filter(record)
    assert record.getMessage() == 'HTTP Request: GET x?api_key=*** "200"'
    plain = logging.LogRecord("httpx", logging.INFO, __file__, 1, "GET %s", ("x?q=1",), None)
    RedactSecrets().filter(plain)
    assert plain.args == ("x?q=1",)
