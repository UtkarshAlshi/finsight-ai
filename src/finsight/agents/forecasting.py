"""Forecasting agent: calls the Prophet ML service for revenue forecasts."""

from __future__ import annotations

import asyncio
from typing import Any

import structlog

from finsight.agents.ml_client import FORECAST_PATH, post_ml
from finsight.agents.state import GraphState
from finsight.agents.tickers import extract_tickers
from finsight.config import Settings

logger = structlog.get_logger()

_MAX_TICKERS = 3


async def forecasting_node(state: GraphState, settings: Settings) -> dict[str, Any]:
    """LangGraph node: request revenue forecasts from the Prophet ML service."""
    tickers = extract_tickers(state.question)[:_MAX_TICKERS]
    if not tickers:
        return {"ml_outputs": {"forecast": None}}

    results = await asyncio.gather(
        *[_call_forecast_service(settings, t) for t in tickers],
    )
    # Prophet failures come back as an empty forecast list: treat as no forecast.
    forecasts = {t: f for t, f in zip(tickers, results, strict=True) if f and f.get("forecast")}

    logger.info("forecasting.done", tickers=list(forecasts))
    return {"ml_outputs": {"forecast": forecasts or None}}


async def _call_forecast_service(settings: Settings, ticker: str) -> dict[str, Any] | None:
    return await post_ml(
        settings.ml_service_url,
        FORECAST_PATH,
        {"ticker": ticker, "periods": 4},
        timeout=30,
    )
