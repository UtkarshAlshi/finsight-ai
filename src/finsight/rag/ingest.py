"""RAG ingestion pipeline: chunk → embed → upsert into Qdrant + Postgres."""

from __future__ import annotations

import asyncio
from functools import lru_cache

import numpy as np
import structlog
from qdrant_client.models import PointStruct

from finsight.config import Settings
from finsight.ingestion.sec_edgar import Filing
from finsight.rag.chunker import Chunk, chunk_filing
from finsight.rag.embeddings import embedding_dimension, get_embedder
from finsight.rag.stores import PostgresStore, QdrantStore

logger = structlog.get_logger()

_BATCH_SIZE = 32

# Note: to stop SentenceTransformer checking the Hub for model updates once the
# models are cached, export HF_HUB_OFFLINE=1 in the environment (see .env.example).
# It must not be forced here: on a fresh machine it makes the first download fail.


class EmbeddingService:
    """Wraps the shared SentenceTransformer for batch embedding with normalisation."""

    def __init__(self, model_name: str) -> None:
        self._model = get_embedder(model_name)
        self.dimension = embedding_dimension(self._model)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in np.array(vecs)]

    def embed_one(self, text: str) -> list[float]:
        vec = self._model.encode(text, normalize_embeddings=True)
        return list(np.array(vec).tolist())


@lru_cache(maxsize=4)
def _get_embedding_service(model_name: str) -> EmbeddingService:
    """Return a cached EmbeddingService — one instance per model name per process."""
    logger.info("ingest.embedding_model_load", model=model_name)
    return EmbeddingService(model_name)


async def ingest_documents(filings: list[Filing], settings: Settings) -> None:
    """Full pipeline: chunk → embed → upsert for a list of Filing objects."""
    if not filings:
        return

    embedding_svc = _get_embedding_service(settings.embedding_model)
    qdrant = QdrantStore(settings)
    pg = PostgresStore(settings)

    await pg.ensure_schema()
    await qdrant.ensure_collection(vector_size=embedding_svc.dimension)

    for filing in filings:
        chunks = chunk_filing(
            text=filing.raw_text,
            sections=filing.sections,
            ticker=filing.ticker,
            form_type=filing.form_type,
            accession_number=filing.accession_number,
            filing_date=filing.filing_date,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

        # Process in batches
        for i in range(0, len(chunks), _BATCH_SIZE):
            batch = chunks[i : i + _BATCH_SIZE]
            await _upsert_batch(batch, embedding_svc, qdrant, pg)

        logger.info(
            "ingest.filing_complete",
            ticker=filing.ticker,
            form=filing.form_type,
            accession=filing.accession_number,
            total_chunks=len(chunks),
        )


async def _upsert_batch(
    chunks: list[Chunk],
    embedding_svc: EmbeddingService,
    qdrant: QdrantStore,
    pg: PostgresStore,
) -> None:
    texts = [c.text for c in chunks]
    # Embedding is synchronous and slow on CPU; keep the event loop responsive.
    vectors = await asyncio.to_thread(embedding_svc.embed_batch, texts)

    points: list[PointStruct] = []
    rows: list[dict[str, object]] = []
    for chunk, vec in zip(chunks, vectors, strict=True):
        payload = {
            "chunk_id": chunk.chunk_id,
            "text": chunk.text,
            "ticker": chunk.ticker,
            "form_type": chunk.form_type,
            "accession_number": chunk.accession_number,
            "filing_date": chunk.filing_date,
            "section": chunk.section,
            "chunk_index": chunk.chunk_index,
        }
        points.append(PointStruct(id=chunk.chunk_id, vector=vec, payload=payload))
        rows.append({k: v for k, v in payload.items() if k != "chunk_index"})

    # One transaction per batch instead of one commit per chunk.
    await pg.store_chunks(rows)
    await qdrant.upsert(points)
