"""Sentiment agent: calls the FinBERT ML service on retrieved filing excerpts."""

from __future__ import annotations

from typing import Any

import structlog

from finsight.agents.ml_client import SENTIMENT_PATH, post_ml
from finsight.agents.state import GraphState
from finsight.config import Settings

logger = structlog.get_logger()


async def sentiment_node(state: GraphState, settings: Settings) -> dict[str, Any]:
    """LangGraph node: run FinBERT sentiment on retrieved context snippets.

    Must run *after* the research node — it scores the retrieved excerpts.
    """
    snippets = [
        chunk.get("text", "")[:512] for chunk in state.retrieved_context[:5] if chunk.get("text")
    ]
    if not snippets:
        return {"ml_outputs": {"sentiment": None}}

    scores = await _call_sentiment_service(settings, snippets)
    if not scores:
        return {"ml_outputs": {"sentiment": None}}

    aggregate = _aggregate_scores(scores)
    logger.info("sentiment.done", snippets=len(snippets), aggregate=aggregate)
    return {"ml_outputs": {"sentiment": {"scores": scores, "aggregate": aggregate}}}


async def _call_sentiment_service(settings: Settings, texts: list[str]) -> list[dict[str, Any]]:
    data = await post_ml(settings.ml_service_url, SENTIMENT_PATH, {"texts": texts}, timeout=15)
    if not data:
        return []
    predictions: list[dict[str, Any]] = data.get("predictions", [])
    return predictions


def _aggregate_scores(scores: list[dict[str, Any]]) -> dict[str, float]:
    if not scores:
        return {"positive": 0.0, "negative": 0.0, "neutral": 0.0}

    totals: dict[str, float] = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
    for score in scores:
        label = str(score.get("label", "neutral")).lower()
        conf = float(score.get("score", 0.0))
        if label in totals:
            totals[label] += conf

    n = len(scores)
    return {k: round(v / n, 4) for k, v in totals.items()}
