from collections.abc import AsyncIterator, Callable

import httpx
import pytest

from litsynth.sources import RateLimiter, SourceHttp, SourceSettings


async def _no_sleep(_: float) -> None:
    return None


@pytest.fixture
async def make_http() -> AsyncIterator[Callable[[str], SourceHttp]]:
    """A `SourceHttp` that never waits, over a real client that respx intercepts."""
    async with httpx.AsyncClient() as client:

        def make(name: str) -> SourceHttp:
            settings = SourceSettings(max_retries=0)
            limiter = RateLimiter(50, sleep=_no_sleep)
            return SourceHttp(name, client, settings, limiter=limiter, sleep=_no_sleep)

        yield make
