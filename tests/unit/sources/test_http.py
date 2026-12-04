import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime

import httpx
import pytest
import respx

from litsynth import __version__
from litsynth.core.errors import SourceError
from litsynth.core.settings import Settings
from litsynth.sources import RateLimiter, SourceHttp, SourceSettings, build_http_client
from litsynth.sources.http import MAX_BACKOFF_SECONDS, retry_after_seconds, user_agent

URL = "https://api.example.org/search"


class FakeClock:
    """A clock that only moves when the code under test sleeps."""

    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make_http(clock: FakeClock, client: httpx.AsyncClient, **settings: float) -> SourceHttp:
    source_settings = SourceSettings.model_validate(settings)
    limiter = RateLimiter(source_settings.rate_per_second, clock=clock, sleep=clock.sleep)
    return SourceHttp(
        "example", client, source_settings, limiter=limiter, sleep=clock.sleep, jitter=lambda: 0.5
    )


# --- user agent and client ---------------------------------------------------------------


def test_user_agent_includes_contact_only_when_set() -> None:
    settings = Settings(_env_file=None)
    assert user_agent(settings) == (
        f"litsynth/{__version__} (https://github.com/fcortesj98/litsynth)"
    )
    with_email = settings.model_copy(update={"contact_email": "team@example.org"})
    assert user_agent(with_email).endswith("; mailto:team@example.org)")


async def test_client_sends_the_user_agent() -> None:
    settings = Settings(_env_file=None).model_copy(update={"contact_email": "team@example.org"})
    async with build_http_client(settings) as client, respx.mock:
        route = respx.get(URL).respond(200)
        await client.get(URL)
    assert "mailto:team@example.org" in route.calls.last.request.headers["User-Agent"]


# --- rate limiter --------------------------------------------------------------------------


async def test_rate_limiter_spaces_calls() -> None:
    clock = FakeClock()
    limiter = RateLimiter(2, clock=clock, sleep=clock.sleep)
    for _ in range(3):
        await limiter.wait()
    assert clock.sleeps == [0.5, 0.5]


async def test_rate_limiter_does_not_wait_after_a_pause() -> None:
    clock = FakeClock()
    limiter = RateLimiter(1, clock=clock, sleep=clock.sleep)
    await limiter.wait()
    clock.now += 5
    await limiter.wait()
    assert clock.sleeps == []


async def test_rate_limiter_serializes_concurrent_callers() -> None:
    clock = FakeClock()
    limiter = RateLimiter(4, clock=clock, sleep=clock.sleep)
    await asyncio.gather(*(limiter.wait() for _ in range(4)))
    assert clock.sleeps == [0.25, 0.25, 0.25]


def test_rate_limiter_rejects_a_zero_rate() -> None:
    with pytest.raises(ValueError, match="rate_per_second"):
        RateLimiter(0)


# --- Retry-After -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (None, None),
        ("7", 7.0),
        ("Wed, 02 Dec 2026 10:00:30 GMT", 30.0),
        ("Wed, 02 Dec 2026 09:59:00 GMT", 0.0),
        ("soon", None),
    ],
)
def test_retry_after_seconds(header: str | None, expected: float | None) -> None:
    headers = {"Retry-After": header} if header is not None else {}
    response = httpx.Response(429, headers=headers)
    now = datetime(2026, 12, 2, 10, 0, 0, tzinfo=UTC)
    assert retry_after_seconds(response, now=now) == expected


def test_retry_after_seconds_uses_the_current_time() -> None:
    response = httpx.Response(429, headers={"Retry-After": "Mon, 01 Jan 2001 00:00:00 GMT"})
    assert retry_after_seconds(response) == 0.0


# --- requests and retries ----------------------------------------------------------------


@respx.mock
async def test_get_json_returns_the_body_and_passes_params() -> None:
    route = respx.get(URL).respond(200, json={"results": [1]})
    clock = FakeClock()
    async with httpx.AsyncClient() as client:
        http = make_http(clock, client)
        assert await http.get_json(URL, params={"q": "rag"}) == {"results": [1]}
    assert route.calls.last.request.url.params["q"] == "rag"


@respx.mock
async def test_get_text_returns_the_body() -> None:
    respx.get(URL).respond(200, text="<feed/>")
    async with httpx.AsyncClient() as client:
        assert await make_http(FakeClock(), client).get_text(URL) == "<feed/>"


@respx.mock
async def test_retries_429_honouring_retry_after() -> None:
    route = respx.get(URL)
    route.side_effect = [
        httpx.Response(429, headers={"Retry-After": "4"}),
        httpx.Response(200, json={}),
    ]
    clock = FakeClock()
    async with httpx.AsyncClient() as client:
        await make_http(clock, client).get_json(URL)
    assert route.call_count == 2
    assert 4.0 in clock.sleeps


@respx.mock
async def test_retry_after_is_capped() -> None:
    route = respx.get(URL)
    route.side_effect = [
        httpx.Response(503, headers={"Retry-After": "3600"}),
        httpx.Response(200, json={}),
    ]
    clock = FakeClock()
    async with httpx.AsyncClient() as client:
        await make_http(clock, client).get_json(URL)
    assert MAX_BACKOFF_SECONDS in clock.sleeps


@respx.mock
async def test_retries_5xx_and_timeouts_with_exponential_backoff() -> None:
    route = respx.get(URL)
    route.side_effect = [
        httpx.Response(503),
        httpx.ReadTimeout("slow"),
        httpx.ConnectError("refused"),
        httpx.Response(200, json={"ok": True}),
    ]
    clock = FakeClock()
    async with httpx.AsyncClient() as client:
        # A high rate so the limiter never waits and only backoff sleeps are recorded.
        http = make_http(clock, client, rate_per_second=50)
        assert await http.get_json(URL) == {"ok": True}
    # jitter 0.5 gives a factor of 1.0: 1, 2, 4 seconds.
    assert clock.sleeps == [1.0, 2.0, 4.0]


@respx.mock
async def test_gives_up_after_max_retries() -> None:
    route = respx.get(URL).respond(500, text="  internal\n error ")
    async with httpx.AsyncClient() as client:
        http = make_http(FakeClock(), client, max_retries=2)
        with pytest.raises(SourceError) as caught:
            await http.get_json(URL)
    assert route.call_count == 3
    assert caught.value.source == "example"
    assert caught.value.detail == "HTTP 500: internal error, after 3 attempt(s)"


@respx.mock
async def test_timeout_after_max_retries() -> None:
    respx.get(URL).mock(side_effect=httpx.ConnectTimeout("slow"))
    async with httpx.AsyncClient() as client:
        http = make_http(FakeClock(), client, max_retries=0)
        with pytest.raises(SourceError, match="timed out, after 1 attempt"):
            await http.get_json(URL)


@respx.mock
async def test_other_4xx_fail_at_once() -> None:
    route = respx.get(URL).respond(400)
    async with httpx.AsyncClient() as client:
        with pytest.raises(SourceError) as caught:
            await make_http(FakeClock(), client).get_json(URL)
    assert route.call_count == 1
    assert caught.value.detail == "HTTP 400"


@pytest.mark.parametrize("status", [401, 403])
@respx.mock
async def test_auth_errors_point_to_the_key(status: int) -> None:
    respx.get(URL).respond(status)
    async with httpx.AsyncClient() as client:
        with pytest.raises(SourceError, match=r"check it in \.env"):
            await make_http(FakeClock(), client).get_json(URL)


@respx.mock
async def test_invalid_json_is_a_source_error() -> None:
    respx.get(URL).respond(200, text="<html>")
    async with httpx.AsyncClient() as client:
        with pytest.raises(SourceError, match="invalid JSON"):
            await make_http(FakeClock(), client).get_json(URL)


async def test_default_limiter_and_jitter() -> None:
    async with httpx.AsyncClient() as client:
        http = SourceHttp("example", client, SourceSettings(rate_per_second=2))
    assert http.limiter.interval == 0.5
    assert 0.5 <= http.backoff(0, None) <= 1.5


@respx.mock
async def test_recorded_fixture_round_trip(fixture_text: Callable[..., str]) -> None:
    body = fixture_text("sources", "paper_search", "search_hal.json")
    respx.get(URL).respond(200, text=body)
    async with httpx.AsyncClient() as client:
        assert await make_http(FakeClock(), client).get_json(URL) == json.loads(body)
