"""Request-scoped dependencies: Redis-backed rate limiting and the semantic cache.

Both features existed (``rate_limit.py``, ``llm/cache.py``) but were never wired
into any endpoint. They are attached here and *fail open*: if Redis is down, a
query is still answered, just without rate limiting or caching.
"""

from __future__ import annotations

import hmac
import json
import re
from typing import Any

import structlog
from fastapi import Request
from redis.asyncio import Redis
from redis.exceptions import RedisError

from finsight.agents.tickers import extract_tickers
from finsight.api.rate_limit import TokenBucketRateLimiter, get_client_key
from finsight.config import Settings, get_settings
from finsight.errors import AuthError, FinSightError
from finsight.llm.cache import SemanticCache
from finsight.rag.retriever import get_loaded_embedder

logger = structlog.get_logger()

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_FY_RE = re.compile(r"\bfy\s?'?(\d{2,4})\b", re.IGNORECASE)
_QUARTER_RE = re.compile(r"\bq([1-4])\b", re.IGNORECASE)

# Financial measures that embed close together but need different answers
# ("Apple net sales 2024" vs "Apple net income 2024"). Order matters: more
# specific phrases are checked first and consume their text.
_MEASURES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("net_income", re.compile(r"\bnet\s+(income|earnings|profit)\b", re.I)),
    ("operating_income", re.compile(r"\boperating\s+(income|profit)\b|\bebit\b", re.I)),
    ("gross_margin", re.compile(r"\bgross\s+(margin|profit)\b", re.I)),
    ("operating_margin", re.compile(r"\boperating\s+margin\b", re.I)),
    ("margin", re.compile(r"\bmargins?\b", re.I)),
    ("eps", re.compile(r"\beps\b|\bearnings\s+per\s+share\b", re.I)),
    ("cash_flow", re.compile(r"\b(free\s+)?cash\s+flows?\b", re.I)),
    ("debt", re.compile(r"\bdebt\b|\bborrowings?\b", re.I)),
    ("expenses", re.compile(r"\b(r&d|research\s+and\s+development|expenses?|costs?)\b", re.I)),
    ("buybacks", re.compile(r"\b(buybacks?|repurchases?|dividends?)\b", re.I)),
    ("risk", re.compile(r"\brisks?\b", re.I)),
    ("guidance", re.compile(r"\b(outlook|guidance|forecast|projection)s?\b", re.I)),
    ("sentiment", re.compile(r"\bsentiment\b", re.I)),
    ("revenue", re.compile(r"\b(revenues?|net\s+sales|sales|top\s+line)\b", re.I)),
    ("income", re.compile(r"\b(income|earnings|profits?)\b", re.I)),
)


def _measures(question: str) -> list[str]:
    found: list[str] = []
    text = question
    for name, pattern in _MEASURES:
        if pattern.search(text):
            found.append(name)
            text = pattern.sub(" ", text)
    return sorted(found)


class Services:
    """Process-wide clients created in the app lifespan and stored on ``app.state``."""

    def __init__(self, settings: Settings, redis: Redis[bytes] | None = None) -> None:
        self.settings = settings
        self.redis = redis
        self.rate_limiter: TokenBucketRateLimiter | None = None
        if redis is not None and settings.rate_limit_enabled:
            window = max(settings.rate_limit_window_seconds, 1)
            self.rate_limiter = TokenBucketRateLimiter(
                redis,
                capacity=settings.rate_limit_requests,
                rate=settings.rate_limit_requests / window,
            )
        self._cache: SemanticCache | None = None

    @property
    def cache(self) -> SemanticCache | None:
        """Semantic cache, built lazily so it can reuse the retriever's embedder."""
        if self._cache is not None:
            return self._cache
        if self.redis is None or not self.settings.semantic_cache_enabled:
            return None
        embedder = get_loaded_embedder()
        if embedder is None:  # models not warmed (e.g. tests) — skip caching
            return None
        self._cache = SemanticCache(
            self.redis,
            model_name=self.settings.embedding_model,
            threshold=self.settings.semantic_cache_threshold,
            ttl_seconds=self.settings.redis_ttl_seconds,
            embedder=embedder,
        )
        return self._cache

    async def close(self) -> None:
        if self.redis is not None:
            await self.redis.aclose()  # type: ignore[attr-defined]  # redis>=5; stubs lag


def get_services(request: Request) -> Services:
    services = getattr(request.app.state, "services", None)
    if services is None:
        # App used without its lifespan (tests, scripts): no Redis-backed features.
        services = Services(get_settings())
        request.app.state.services = services
    assert isinstance(services, Services)
    return services


async def enforce_rate_limit(request: Request) -> None:
    """FastAPI dependency: raise RateLimitError when the client's bucket is empty."""
    services = get_services(request)
    if services.rate_limiter is None:
        return
    key = get_client_key(request) if services.settings.trust_forwarded_for else _peer(request)
    try:
        await services.rate_limiter.check(key)
    except RedisError as exc:
        logger.warning("rate_limit.redis_unavailable", error=str(exc))


def _peer(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def require_admin(request: Request) -> None:
    """FastAPI dependency: admin endpoints need ``X-Admin-Key`` == ADMIN_API_KEY."""
    settings = get_services(request).settings
    if settings.admin_api_key is None:
        raise AdminDisabledError("Admin API is disabled: set ADMIN_API_KEY to enable it.")
    supplied = request.headers.get("X-Admin-Key", "")
    if not hmac.compare_digest(supplied, settings.admin_api_key.get_secret_value()):
        raise AuthError("Invalid or missing X-Admin-Key header.")


class AdminDisabledError(FinSightError):
    status_code = 503
    error_code = "admin_disabled"


def cache_namespace(question: str) -> str:
    """Entities embeddings cannot tell apart: tickers, years, quarters and the measure asked for.

    A cache hit is only considered between questions that agree on all of them.
    """
    tickers = sorted(extract_tickers(question))
    years = sorted(set(_YEAR_RE.findall(question)))
    fys = sorted({m[-2:] for m in _FY_RE.findall(question)})
    quarters = sorted({f"q{q}" for q in _QUARTER_RE.findall(question)})
    measures = _measures(question)
    return "|".join(
        ["-".join(tickers), "-".join(years), "-".join(fys), "-".join(quarters), "-".join(measures)]
    )


async def cache_get(services: Services, question: str) -> dict[str, Any] | None:
    cache = services.cache
    if cache is None:
        return None
    try:
        raw = await cache.get(question, namespace=cache_namespace(question))
    except RedisError as exc:
        logger.warning("cache.redis_unavailable", error=str(exc))
        return None
    if raw is None:
        return None
    try:
        data: dict[str, Any] = json.loads(raw)
        return data
    except json.JSONDecodeError:
        return None


async def cache_set(services: Services, question: str, payload: dict[str, Any]) -> None:
    cache = services.cache
    if cache is None:
        return
    try:
        await cache.set(question, json.dumps(payload), namespace=cache_namespace(question))
    except RedisError as exc:
        logger.warning("cache.redis_unavailable", error=str(exc))
