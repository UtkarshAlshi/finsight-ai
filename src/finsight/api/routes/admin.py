"""Admin endpoints: knowledge-base stats and on-demand ingestion.

Everything except ``/status`` requires the ``X-Admin-Key`` header to match
``ADMIN_API_KEY``; with no key configured the admin API is disabled (503).
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any, Literal

import structlog
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from finsight.api.deps import get_services, require_admin
from finsight.errors import NotFoundError
from finsight.ingestion.pipeline import ingest_tickers
from finsight.rag.stores import PostgresStore, QdrantStore

logger = structlog.get_logger()
router = APIRouter()

_MAX_JOBS = 50
_JOBS: dict[str, IngestJob] = {}
_TASKS: set[asyncio.Task[None]] = set()  # keep strong refs so tasks aren't GC'd


class StatusResponse(BaseModel):
    status: str


class TickerStats(BaseModel):
    ticker: str
    chunks: int
    filings: int
    latest_filing: str | None = None


class StatsResponse(BaseModel):
    tickers: list[TickerStats]
    total_chunks: int
    qdrant_points: int | None


class IngestRequest(BaseModel):
    tickers: list[str] = Field(..., min_length=1, max_length=20)
    dry_run: bool = False


class IngestJob(BaseModel):
    job_id: str
    status: Literal["queued", "running", "succeeded", "failed"] = "queued"
    tickers: list[str]
    dry_run: bool = False
    created_at: str
    finished_at: str | None = None
    results: list[dict[str, Any]] = []
    error: str | None = None


@router.get("/status", response_model=StatusResponse)
async def admin_status() -> StatusResponse:
    return StatusResponse(status="ok")


@router.get("/stats", response_model=StatsResponse, dependencies=[Depends(require_admin)])
async def stats(request: Request) -> StatsResponse:
    """Chunks and filings per ticker in Postgres, plus the Qdrant point count."""
    settings = get_services(request).settings
    rows = await PostgresStore(settings).chunk_counts()
    qdrant_points: int | None
    try:
        qdrant_points = await QdrantStore(settings).count()
    except Exception as exc:
        logger.warning("admin.qdrant_count_failed", error=str(exc))
        qdrant_points = None
    tickers = [
        TickerStats(
            ticker=r["ticker"],
            chunks=int(r["chunks"]),
            filings=int(r["filings"]),
            latest_filing=str(r["latest_filing"]) if r["latest_filing"] else None,
        )
        for r in rows
    ]
    return StatsResponse(
        tickers=tickers,
        total_chunks=sum(t.chunks for t in tickers),
        qdrant_points=qdrant_points,
    )


@router.post(
    "/ingest", response_model=IngestJob, status_code=202, dependencies=[Depends(require_admin)]
)
async def start_ingest(body: IngestRequest, request: Request) -> IngestJob:
    """Start a background ingestion job; poll ``GET /admin/ingest/{job_id}`` for progress."""
    settings = get_services(request).settings
    tickers = sorted({t.strip().upper() for t in body.tickers if t.strip()})
    job = IngestJob(
        job_id=uuid.uuid4().hex,
        tickers=tickers,
        dry_run=body.dry_run,
        created_at=datetime.now(UTC).isoformat(),
    )
    _register(job)

    async def _run() -> None:
        job.status = "running"
        try:
            results = await ingest_tickers(tickers, settings, dry_run=body.dry_run)
            job.results = [asdict(r) for r in results]
            failed = any(r.errors for r in results)
            job.status = (
                "failed" if failed and not any(r.ingested for r in results) else "succeeded"
            )
        except Exception as exc:
            logger.exception("admin.ingest_failed", job_id=job.job_id)
            job.status = "failed"
            job.error = str(exc)
        finally:
            job.finished_at = datetime.now(UTC).isoformat()

    task = asyncio.create_task(_run())
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)
    logger.info("admin.ingest_started", job_id=job.job_id, tickers=tickers)
    return job


@router.get("/ingest/{job_id}", response_model=IngestJob, dependencies=[Depends(require_admin)])
async def get_ingest_job(job_id: str) -> IngestJob:
    job = _JOBS.get(job_id)
    if job is None:
        raise NotFoundError(f"No ingest job {job_id}")
    return job


@router.get("/ingest", response_model=list[IngestJob], dependencies=[Depends(require_admin)])
async def list_ingest_jobs() -> list[IngestJob]:
    return sorted(_JOBS.values(), key=lambda j: j.created_at, reverse=True)


def _register(job: IngestJob) -> None:
    _JOBS[job.job_id] = job
    if len(_JOBS) > _MAX_JOBS:
        oldest = sorted(_JOBS.values(), key=lambda j: j.created_at)[: len(_JOBS) - _MAX_JOBS]
        for old in oldest:
            _JOBS.pop(old.job_id, None)
