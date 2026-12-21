"""Health (liveness), readiness and ping endpoints."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

import aiohttp
import structlog
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import text

from finsight.api.deps import get_services
from finsight.db import get_engine
from finsight.obs.tracing import get_tracer
from finsight.rag.stores import QdrantStore

logger = structlog.get_logger()
tracer = get_tracer()
router = APIRouter()

_CHECK_TIMEOUT = 3.0


class HealthResponse(BaseModel):
    status: str
    version: str


class PingResponse(BaseModel):
    message: str
    traced: bool


class DependencyStatus(BaseModel):
    ok: bool
    latency_ms: float
    error: str | None = None
    required: bool = True


class ReadyResponse(BaseModel):
    status: str
    dependencies: dict[str, DependencyStatus]


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness: the process is up. Does not touch dependencies."""
    return HealthResponse(status="ok", version="0.2.0")


@router.get("/ready", response_model=ReadyResponse)
async def ready(request: Request) -> JSONResponse:
    """Readiness: required dependencies (Postgres, Qdrant) answer; Redis/ML are optional."""
    services = get_services(request)
    settings = services.settings

    async def _postgres() -> None:
        async with get_engine(settings.postgres_dsn).connect() as conn:
            await conn.execute(text("SELECT 1"))

    async def _qdrant() -> None:
        await QdrantStore(settings).client.get_collections()

    async def _redis() -> None:
        if services.redis is None:
            raise RuntimeError("not configured")
        await services.redis.ping()

    async def _ml() -> None:
        url = settings.ml_service_url.rstrip("/") + "/health"
        async with (
            aiohttp.ClientSession() as session,
            session.get(url, timeout=aiohttp.ClientTimeout(total=_CHECK_TIMEOUT)) as resp,
        ):
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}")

    checks: dict[str, tuple[Callable[[], Awaitable[None]], bool]] = {
        "postgres": (_postgres, True),
        "qdrant": (_qdrant, True),
        "redis": (_redis, False),
        "ml_service": (_ml, False),
    }
    results = await asyncio.gather(*[_timed(fn, req) for fn, req in checks.values()])
    deps = dict(zip(checks, results, strict=True))
    is_ready = all(d.ok for d in deps.values() if d.required)
    body = ReadyResponse(status="ready" if is_ready else "not_ready", dependencies=deps)
    return JSONResponse(status_code=200 if is_ready else 503, content=body.model_dump())


async def _timed(fn: Callable[[], Awaitable[None]], required: bool) -> DependencyStatus:
    start = time.perf_counter()
    try:
        await asyncio.wait_for(fn(), timeout=_CHECK_TIMEOUT)
        return DependencyStatus(
            ok=True, latency_ms=round((time.perf_counter() - start) * 1000, 1), required=required
        )
    except Exception as exc:
        return DependencyStatus(
            ok=False,
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
            error=str(exc)[:200] or type(exc).__name__,
            required=required,
        )


@router.get("/ping", response_model=PingResponse)
async def ping() -> PingResponse:
    with tracer.start_as_current_span("ping") as span:
        span.set_attribute("custom.test", "true")
        logger.info("ping.received")
        return PingResponse(message="pong", traced=True)
