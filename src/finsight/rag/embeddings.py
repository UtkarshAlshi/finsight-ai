"""Process-wide embedding model cache shared by retrieval, ingestion and the semantic cache.

Previously the retriever, the ingestion pipeline and the semantic cache each
loaded their own SentenceTransformer, so the same 1.3 GB model could sit in
memory two or three times.
"""

from __future__ import annotations

from functools import lru_cache

import structlog
import torch
from sentence_transformers import SentenceTransformer

logger = structlog.get_logger()


def select_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@lru_cache(maxsize=4)
def get_embedder(model_name: str) -> SentenceTransformer:
    """Load (once) and return the SentenceTransformer for ``model_name``."""
    device = select_device()
    logger.info("embedding.model_load", model=model_name, device=device)
    return SentenceTransformer(model_name, device=device)


def embedding_dimension(model: SentenceTransformer) -> int:
    dim = model.get_sentence_embedding_dimension()
    if dim is None:  # pragma: no cover - only for exotic custom models
        dim = len(model.encode("dimension probe"))
    return int(dim)
