# Recorded source responses

Real public responses from the open scholarly APIs, trimmed to a few records, used by the
unit tests through the `fixture_text` fixture (`tests/conftest.py`). One folder per source.

When recording a new one:

- Use a generic query and no API key or contact email, so the request holds nothing personal.
- Keep only the records and fields the test needs.
- Check that the file holds no key, email, token or internal host before committing.
