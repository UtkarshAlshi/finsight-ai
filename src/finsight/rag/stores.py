"""Qdrant vector store wrapper + Postgres async wrapper for BM25 retrieval."""

from __future__ import annotations

import asyncio
from typing import Any

import structlog
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)
from sqlalchemy import text

from finsight.config import Settings
from finsight.db import ensure_schema, get_engine
from finsight.errors import RetrievalError

logger = structlog.get_logger()

# bge-large-en-v1.5 output dimension. Only a default: ingestion passes the real
# dimension of the configured embedding model to ensure_collection().
DEFAULT_VECTOR_SIZE = 1024

# Qdrant's async client wraps an httpx client bound to the event loop that
# created it, so clients are cached per (url, loop).
_QDRANT_CLIENTS: dict[tuple[str, int], AsyncQdrantClient] = {}

# BM25 query. plainto_tsquery() ANDs every term, so a natural-language question
# ("What were Apple's main revenue drivers in fiscal 2023?") only matched chunks
# containing *every* word — in practice almost none. Rewriting the operators to
# OR lets ts_rank_cd do the ranking, which is how BM25-style retrieval behaves.
_BM25_SQL = """
    WITH q AS (
        SELECT replace(plainto_tsquery('english', :query)::text, '&', '|')::tsquery AS tsq
    )
    SELECT
        chunk_id,
        text,
        ticker,
        form_type,
        accession_number,
        filing_date,
        section,
        ts_rank_cd(search_vector, q.tsq) AS rank
    FROM document_chunks, q
    WHERE search_vector @@ q.tsq
    {ticker_filter}
    ORDER BY rank DESC
    LIMIT :top_k
"""

_UPSERT_SQL = """
    INSERT INTO document_chunks
        (chunk_id, text, ticker, form_type,
         accession_number, filing_date, section, search_vector)
    VALUES
        (:chunk_id, :text, :ticker, :form_type,
         :accession_number, :filing_date, :section,
         to_tsvector('english', :text))
    ON CONFLICT (chunk_id) DO UPDATE
        SET text = EXCLUDED.text,
            ticker = EXCLUDED.ticker,
            form_type = EXCLUDED.form_type,
            accession_number = EXCLUDED.accession_number,
            filing_date = EXCLUDED.filing_date,
            section = EXCLUDED.section,
            search_vector = EXCLUDED.search_vector
"""


def _get_qdrant_client(url: str, api_key: str | None) -> AsyncQdrantClient:
    try:
        loop_id = id(asyncio.get_running_loop())
    except RuntimeError:
        loop_id = 0
    key = (url, loop_id)
    client = _QDRANT_CLIENTS.get(key)
    if client is None:
        client = AsyncQdrantClient(url=url, api_key=api_key)
        _QDRANT_CLIENTS[key] = client
    return client


class QdrantStore:
    """Thin async wrapper around Qdrant for document vector storage and search."""

    def __init__(self, settings: Settings) -> None:
        self._client = _get_qdrant_client(settings.qdrant_url, settings.qdrant_api_key or None)
        self._collection = settings.qdrant_collection

    @property
    def client(self) -> AsyncQdrantClient:
        return self._client

    async def ensure_collection(self, vector_size: int = DEFAULT_VECTOR_SIZE) -> None:
        """Create the collection if missing; fail loudly on a dimension mismatch."""
        existing = await self._client.get_collections()
        names = [c.name for c in existing.collections]
        if self._collection not in names:
            await self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            logger.info("qdrant.collection_created", name=self._collection, size=vector_size)
            return

        info = await self._client.get_collection(self._collection)
        vectors = info.config.params.vectors
        current = getattr(vectors, "size", None)
        if current is not None and current != vector_size:
            raise RetrievalError(
                f"Qdrant collection '{self._collection}' stores {current}-dim vectors but the "
                f"embedding model produces {vector_size}-dim vectors. Re-ingest with "
                "`scripts/seed_qdrant.py --reset` after changing EMBEDDING_MODEL."
            )

    async def delete_collection(self) -> None:
        existing = await self._client.get_collections()
        if self._collection in [c.name for c in existing.collections]:
            await self._client.delete_collection(self._collection)
            logger.info("qdrant.collection_deleted", name=self._collection)

    async def count(self) -> int:
        result = await self._client.count(collection_name=self._collection, exact=True)
        return int(result.count)

    async def upsert(self, points: list[PointStruct]) -> None:
        """Upsert a batch of points into the collection."""
        if not points:
            return
        await self._client.upsert(
            collection_name=self._collection,
            points=points,
            wait=True,
        )
        logger.debug("qdrant.upserted", count=len(points))

    async def search(
        self,
        query_vector: list[float],
        top_k: int = 20,
        filter_: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Dense vector search. Returns list of payload dicts with score."""
        try:
            qdrant_filter = None
            if filter_:
                conditions: list[FieldCondition] = [
                    FieldCondition(key=k, match=MatchValue(value=v)) for k, v in filter_.items()
                ]
                qdrant_filter = Filter(must=conditions)  # type: ignore[arg-type]

            results = await self._client.search(
                collection_name=self._collection,
                query_vector=query_vector,
                limit=top_k,
                query_filter=qdrant_filter,
                with_payload=True,
            )
            return [
                {**r.payload, "_score": r.score, "_id": str(r.id)} for r in results if r.payload
            ]
        except Exception as exc:
            raise RetrievalError(f"Qdrant search failed: {exc}") from exc


class PostgresStore:
    """Async Postgres client for BM25 full-text search via tsvector."""

    def __init__(self, settings: Settings) -> None:
        self._engine = get_engine(settings.postgres_dsn)

    @property
    def engine(self) -> Any:
        return self._engine

    async def ensure_schema(self) -> None:
        await ensure_schema(self._engine)

    async def bm25_search(
        self,
        query: str,
        top_k: int = 20,
        ticker: str | None = None,
    ) -> list[dict[str, Any]]:
        """BM25-style search using Postgres tsvector + ts_rank_cd (OR semantics)."""
        try:
            sql = _BM25_SQL.format(ticker_filter="AND ticker = :ticker" if ticker else "")
            params: dict[str, Any] = {"query": query, "top_k": top_k}
            if ticker:
                params["ticker"] = ticker
            async with self._engine.connect() as conn:
                result = await conn.execute(text(sql), params)
                return [dict(r) for r in result.mappings().all()]
        except Exception as exc:
            raise RetrievalError(f"BM25 search failed: {exc}") from exc

    async def store_chunk(self, chunk_data: dict[str, Any]) -> None:
        """Insert or update a single chunk row."""
        await self.store_chunks([chunk_data])

    async def store_chunks(self, chunks: list[dict[str, Any]]) -> None:
        """Insert or update many chunk rows in a single transaction."""
        if not chunks:
            return
        async with self._engine.begin() as conn:
            await conn.execute(text(_UPSERT_SQL), chunks)

    async def chunk_counts(self) -> list[dict[str, Any]]:
        """Chunk and filing counts per ticker (for the admin stats endpoint)."""
        sql = """
            SELECT ticker,
                   COUNT(*) AS chunks,
                   COUNT(DISTINCT accession_number) AS filings,
                   MAX(filing_date) AS latest_filing
            FROM document_chunks
            GROUP BY ticker
            ORDER BY ticker
        """
        async with self._engine.connect() as conn:
            result = await conn.execute(text(sql))
            return [dict(r) for r in result.mappings().all()]
