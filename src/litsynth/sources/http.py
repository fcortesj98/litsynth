"""HTTP access shared by the direct source clients: user agent, rate limiting and retries.

Every request to a source goes through `SourceHttp`, which waits for the source's rate
limiter, retries transient failures (429, 5xx, timeouts and connection errors) with
exponential backoff and jitter, honours ``Retry-After``, and reports any final failure as a
`SourceError`. The shared `httpx.AsyncClient` honours the standard proxy variables.
"""

import asyncio
import logging
import random
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from litsynth import __version__
from litsynth.core.errors import SourceError
from litsynth.core.settings import Settings
from litsynth.sources.config import SourceSettings

PROJECT_URL = "https://github.com/fcortesj98/litsynth"
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_BACKOFF_SECONDS = 60.0

_SECRET_PARAMS = re.compile(r"((?:api_key|apikey|api-key|key|token)=)[^&\s\"']+", re.IGNORECASE)

Sleep = Callable[[float], Awaitable[None]]


def redact(text: str) -> str:
    """``text`` with the values of API-key query parameters replaced by ``***``."""
    return _SECRET_PARAMS.sub(r"\g<1>***", text)


class RedactSecrets(logging.Filter):
    """Keeps API keys sent as query parameters out of httpx's request log lines."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = redact(message)
        if redacted != message:
            record.msg, record.args = redacted, None
        return True


logging.getLogger("httpx").addFilter(RedactSecrets())
Clock = Callable[[], float]


def user_agent(settings: Settings) -> str:
    """``litsynth/<version> (<project URL>; mailto:<email>)``, as polite APIs ask for."""
    contact = f"; mailto:{settings.contact_email}" if settings.contact_email else ""
    return f"litsynth/{__version__} ({PROJECT_URL}{contact})"


def build_http_client(settings: Settings) -> httpx.AsyncClient:
    """One client per run, shared by all sources. Proxy variables are honoured."""
    return httpx.AsyncClient(
        headers={"User-Agent": user_agent(settings)},
        follow_redirects=True,
        trust_env=True,
        timeout=httpx.Timeout(30.0),
    )


class RateLimiter:
    """Spaces calls at least ``1 / rate_per_second`` apart. Safe for concurrent callers."""

    def __init__(
        self, rate_per_second: float, *, clock: Clock = time.monotonic, sleep: Sleep = asyncio.sleep
    ) -> None:
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be > 0")
        self.interval = 1.0 / rate_per_second
        self._clock = clock
        self._sleep = sleep
        self._next_slot: float | None = None
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            now = self._clock()
            if self._next_slot is not None and self._next_slot > now:
                await self._sleep(self._next_slot - now)
                now = self._next_slot
            self._next_slot = now + self.interval


def retry_after_seconds(response: httpx.Response, *, now: datetime | None = None) -> float | None:
    """The delay a ``Retry-After`` header asks for (seconds or an HTTP date), if any."""
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return max((when - (now or datetime.now(UTC))).total_seconds(), 0.0)


class SourceHttp:
    """Rate-limited, retrying HTTP access to one source."""

    def __init__(
        self,
        name: str,
        client: httpx.AsyncClient,
        settings: SourceSettings,
        *,
        limiter: RateLimiter | None = None,
        sleep: Sleep = asyncio.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self.name = name
        self.client = client
        self.settings = settings
        self.limiter = limiter or RateLimiter(settings.rate_per_second, sleep=sleep)
        self._sleep = sleep
        self._jitter = jitter

    def backoff(self, attempt: int, response: httpx.Response | None) -> float:
        """Seconds to wait before retry ``attempt + 1``: ``Retry-After``, else jittered 2^n."""
        requested = retry_after_seconds(response) if response is not None else None
        if requested is not None:
            return min(requested, MAX_BACKOFF_SECONDS)
        return min(2.0**attempt * (0.5 + self._jitter()), MAX_BACKOFF_SECONDS)

    async def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        attempts = self.settings.max_retries + 1
        for attempt in range(attempts):
            await self.limiter.wait()
            response: httpx.Response | None = None
            try:
                response = await self.client.request(
                    method, url, timeout=self.settings.timeout_seconds, **kwargs
                )
            except httpx.TimeoutException:
                problem = "timed out"
            except httpx.TransportError as error:
                problem = f"connection failed ({type(error).__name__})"
            else:
                if response.status_code < 400:
                    return response
                problem = _describe_status(response)
                if response.status_code not in RETRYABLE_STATUS:
                    raise SourceError(self.name, problem)
            if attempt + 1 == attempts:
                raise SourceError(self.name, f"{problem}, after {attempts} attempt(s)")
            await self._sleep(self.backoff(attempt, response))
        raise AssertionError("unreachable")  # pragma: no cover

    async def get_json(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        response = await self.request("GET", url, params=params, headers=headers)
        try:
            return response.json()
        except ValueError as error:
            raise SourceError(self.name, f"invalid JSON in response: {error}") from error

    async def get_text(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> str:
        response = await self.request("GET", url, params=params, headers=headers)
        return response.text


def _describe_status(response: httpx.Response) -> str:
    status = response.status_code
    if status in (401, 403):
        return f"HTTP {status}: access refused; if this source uses an API key, check it in .env"
    snippet = " ".join(response.text.split())[:200]
    return f"HTTP {status}" + (f": {snippet}" if snippet else "")
