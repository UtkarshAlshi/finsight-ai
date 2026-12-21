"""HTTP client for the ML service (FinBERT sentiment, Prophet forecasts).

The agents used to POST to ``localhost:8001/predict`` and ``/forecast`` — but
the ML server mounts its sub-apps under ``/sentiment`` and ``/forecast``, so the
real routes are ``/sentiment/predict`` and ``/forecast/forecast``, and inside
docker-compose the service is reachable at ``http://ml:8001``, not localhost.
Both calls always failed and the agents silently returned nothing.
"""

from __future__ import annotations

from typing import Any

import aiohttp
import structlog
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from finsight.errors import CircuitOpenError, MLServiceError
from finsight.llm.circuit_breaker import get_breaker

logger = structlog.get_logger()

SENTIMENT_PATH = "/sentiment/predict"
FORECAST_PATH = "/forecast/forecast"

_TRANSIENT = (aiohttp.ClientConnectionError, TimeoutError, MLServiceError)


class _NotFound(Exception):
    """The ML service answered 404 (e.g. no history for a ticker) — not a failure."""


async def post_ml(
    base_url: str,
    path: str,
    payload: dict[str, Any],
    *,
    timeout: float,
) -> dict[str, Any] | None:
    """POST to the ML service; return JSON or ``None`` when unavailable.

    Never raises: ML outputs are optional enrichment for the answer, so a
    failing ML service must not fail the whole query. A circuit breaker stops
    us waiting on retries while the service is down.
    """
    breaker = get_breaker("ml_service")
    url = base_url.rstrip("/") + path
    try:
        breaker.check()
        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(_TRANSIENT),
            stop=stop_after_attempt(2),
            wait=wait_exponential(min=1, max=5),
            reraise=True,
        ):
            with attempt:
                async with (
                    aiohttp.ClientSession() as session,
                    session.post(
                        url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout)
                    ) as resp,
                ):
                    if resp.status == 404:
                        raise _NotFound(url)
                    if resp.status != 200:
                        raise MLServiceError(f"ML service {path} returned {resp.status}")
                    data: dict[str, Any] = await resp.json()
        breaker.record_success()
        return data
    except _NotFound:
        breaker.record_success()
        logger.debug("ml_service.not_found", path=path)
        return None
    except CircuitOpenError:
        logger.debug("ml_service.circuit_open", path=path)
        return None
    except Exception as exc:
        breaker.record_failure()
        logger.warning("ml_service.unavailable", path=path, error=str(exc))
        return None
