"""Integration tests against live Postgres, Qdrant and Redis (no ML models needed).

Run with the docker-compose stack up (or equivalent local services):
    make up && make migrate && make test-integration

Skipped automatically when a service is unreachable.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import uuid
from urllib.parse import urlparse

import pytest
from qdrant_client.models import PointStruct

from finsight.config import Settings
from finsight.errors import RetrievalError

pytestmark = pytest.mark.integration

_SETTINGS = Settings()


def _reachable(url: str, default_port: int) -> bool:
    parsed = urlparse(url.replace("postgresql+asyncpg", "postgresql"))
    try:
        with socket.create_connection(
            (parsed.hostname or "localhost", parsed.port or default_port), 1
        ):
            return True
    except OSError:
        return False


needs_pg = pytest.mark.skipif(
    not _reachable(_SETTINGS.postgres_dsn, 5432), reason="Postgres not reachable"
)
needs_qdrant = pytest.mark.skipif(
    not _reachable(_SETTINGS.qdrant_url, 6333), reason="Qdrant not reachable"
)
needs_redis = pytest.mark.skipif(
    not _reachable(str(_SETTINGS.redis_url), 6379), reason="Redis not reachable"
)


def _row(chunk_id: str, text: str, ticker: str = "TEST") -> dict[str, object]:
    return {
        "chunk_id": chunk_id,
        "text": text,
        "ticker": ticker,
        "form_type": "10-K",
        "accession_number": "0000000000-26-000001",
        "filing_date": "2026-01-31",
        "section": "item_7_mda",
    }


@needs_pg
def test_alembic_migration_is_idempotent() -> None:
    for _ in range(2):
        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"], check=True, capture_output=True
        )


@needs_pg
@pytest.mark.asyncio
async def test_bm25_uses_or_semantics_and_batch_upsert() -> None:
    from sqlalchemy import text

    from finsight.db import get_engine
    from finsight.rag.stores import PostgresStore

    pg = PostgresStore(_SETTINGS)
    await pg.ensure_schema()
    ticker = f"T{uuid.uuid4().hex[:6].upper()}"
    rows = [
        _row(f"{ticker}-1", "Total net sales increased due to iPhone revenue.", ticker),
        _row(f"{ticker}-2", "Services gross margin expanded this fiscal year.", ticker),
        _row(f"{ticker}-3", "The company repurchased shares.", ticker),
    ]
    try:
        await pg.store_chunks(rows)
        await pg.store_chunks(rows)  # upsert is idempotent

        # A natural-language question: no single chunk contains every term.
        # plainto_tsquery (AND) matched nothing here; OR semantics ranks matches.
        hits = await pg.bm25_search(
            "What drove net sales and services margin growth?", top_k=5, ticker=ticker
        )
        ids = [h["chunk_id"] for h in hits]
        assert set(ids) == {f"{ticker}-1", f"{ticker}-2"}

        counts = {r["ticker"]: r for r in await pg.chunk_counts()}
        assert counts[ticker]["chunks"] == 3
    finally:
        async with get_engine(_SETTINGS.postgres_dsn).begin() as conn:
            await conn.execute(text("DELETE FROM document_chunks WHERE ticker = :t"), {"t": ticker})


@needs_qdrant
@pytest.mark.asyncio
async def test_qdrant_collection_dimension_guard_and_search() -> None:
    from finsight.rag.stores import QdrantStore

    settings = Settings(qdrant_collection=f"test_{uuid.uuid4().hex[:8]}")
    store = QdrantStore(settings)
    try:
        await store.ensure_collection(vector_size=4)
        await store.ensure_collection(vector_size=4)  # no-op when it matches
        with pytest.raises(RetrievalError, match="4-dim"):
            await store.ensure_collection(vector_size=8)

        await store.upsert(
            [
                PointStruct(
                    id=str(uuid.uuid4()), vector=[1, 0, 0, 0], payload={"ticker": "A", "text": "a"}
                ),
                PointStruct(
                    id=str(uuid.uuid4()), vector=[0, 1, 0, 0], payload={"ticker": "B", "text": "b"}
                ),
            ]
        )
        hits = await store.search([1, 0, 0, 0], top_k=2)
        assert hits[0]["ticker"] == "A"
        filtered = await store.search([1, 0, 0, 0], top_k=2, filter_={"ticker": "B"})
        assert [h["ticker"] for h in filtered] == ["B"]
        assert await store.count() == 2
    finally:
        await store.delete_collection()


@needs_redis
@pytest.mark.asyncio
async def test_token_bucket_against_real_redis() -> None:
    from redis.asyncio import Redis

    from finsight.api.rate_limit import TokenBucketRateLimiter
    from finsight.errors import RateLimitError

    redis: Redis[bytes] = Redis.from_url(str(_SETTINGS.redis_url))
    key = f"it-{uuid.uuid4().hex}"
    try:
        limiter = TokenBucketRateLimiter(redis, capacity=3, rate=0.001)
        for _ in range(3):
            await limiter.check(key)
        with pytest.raises(RateLimitError):
            await limiter.check(key)
    finally:
        await redis.delete(f"rl:{key}")
        await redis.aclose()  # type: ignore[attr-defined]


@needs_pg
@needs_qdrant
@pytest.mark.asyncio
async def test_ready_endpoint_reports_dependencies() -> None:
    from httpx import ASGITransport, AsyncClient

    from finsight.api.main import create_app

    app = create_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        resp = await c.get("/ready")
    body = resp.json()
    assert resp.status_code == 200, body
    assert body["dependencies"]["postgres"]["ok"]
    assert body["dependencies"]["qdrant"]["ok"]
