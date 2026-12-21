"""Shared database plumbing: one async engine per process/event loop + the schema.

Before this module every ``PostgresStore`` (one per request) and every analyst
call created its own SQLAlchemy engine — each with its own connection pool that
was never disposed. Engines are now cached and reused.

The schema lives here (not only in the seed script) so the Alembic migration,
ingestion pipeline and ``--reset`` path all create the exact same table.
"""

from __future__ import annotations

import asyncio

import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

logger = structlog.get_logger()

# Engines hold asyncpg connections, which are bound to the event loop that
# opened them, so the cache is keyed by (dsn, loop).
_ENGINES: dict[tuple[str, int], AsyncEngine] = {}

SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS document_chunks (
        chunk_id         TEXT PRIMARY KEY,
        text             TEXT NOT NULL,
        ticker           TEXT NOT NULL,
        form_type        TEXT NOT NULL,
        accession_number TEXT NOT NULL,
        filing_date      TEXT NOT NULL,
        section          TEXT,
        search_vector    tsvector
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_dc_search_vector ON document_chunks USING GIN (search_vector)",
    "CREATE INDEX IF NOT EXISTS idx_dc_ticker ON document_chunks (ticker)",
    "CREATE INDEX IF NOT EXISTS idx_dc_ticker_section ON document_chunks (ticker, section)",
)

DROP_STATEMENTS: tuple[str, ...] = ("DROP TABLE IF EXISTS document_chunks CASCADE",)


def _loop_id() -> int:
    try:
        return id(asyncio.get_running_loop())
    except RuntimeError:
        return 0


def get_engine(dsn: str) -> AsyncEngine:
    """Return a cached async engine for ``dsn`` on the current event loop."""
    key = (dsn, _loop_id())
    engine = _ENGINES.get(key)
    if engine is None:
        engine = create_async_engine(dsn, echo=False, pool_pre_ping=True)
        _ENGINES[key] = engine
    return engine


async def ensure_schema(engine: AsyncEngine) -> None:
    """Create the document_chunks table and indexes if they do not exist."""
    async with engine.begin() as conn:
        for stmt in SCHEMA_STATEMENTS:
            await conn.execute(text(stmt))
    logger.debug("db.schema_ensured")


async def reset_schema(engine: AsyncEngine) -> None:
    """Drop and recreate the schema (destructive — used by ``seed --reset``)."""
    async with engine.begin() as conn:
        for stmt in DROP_STATEMENTS:
            await conn.execute(text(stmt))
    await ensure_schema(engine)


async def dispose_engines() -> None:
    """Dispose every engine opened on the current loop (call at shutdown)."""
    loop_id = _loop_id()
    for key in [k for k in _ENGINES if k[1] == loop_id]:
        await _ENGINES.pop(key).dispose()
