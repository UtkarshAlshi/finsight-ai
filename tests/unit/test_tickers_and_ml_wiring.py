"""Ticker extraction and agent → ML service wiring."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from finsight.agents.state import GraphState
from finsight.agents.tickers import extract_tickers
from finsight.config import Settings


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What was Apple's revenue?", ["AAPL"]),  # company names now resolve
        ("Compare MSFT and Apple margins", ["MSFT", "AAPL"]),
        ("How is Alphabet doing vs GOOG?", ["GOOGL"]),  # GOOG folds into GOOGL
        ("Summarise Part V of the 10-K", []),  # bare "V" is not Visa
        ("What is $V's payment volume?", ["V"]),
        ("visa and walmart results", ["V", "WMT"]),
        ("What is the P/E ratio?", []),
    ],
)
def test_extract_tickers(question: str, expected: list[str]) -> None:
    assert extract_tickers(question) == expected


def test_ml_server_exposes_routes_the_agents_call() -> None:
    """The agents call /sentiment/predict and /forecast/forecast on the unified server."""
    from finsight.agents.ml_client import FORECAST_PATH, SENTIMENT_PATH
    from finsight.ml.server import create_ml_app

    with (
        patch("finsight.ml.server._load_model", return_value=None),
        patch("finsight.ml.sentiment_service._load_model", return_value=None),
        patch(
            "finsight.ml.forecast_service._run_prophet",
            return_value=[{"ds": "2026-09-30", "yhat": 1, "yhat_lower": 0, "yhat_upper": 2}],
        ),
        TestClient(create_ml_app()) as client,
    ):
        assert client.post(SENTIMENT_PATH, json={"texts": ["ok"]}).status_code == 200
        resp = client.post(FORECAST_PATH, json={"ticker": "AAPL", "periods": 1})
        assert resp.status_code == 200
        assert resp.json()["forecast"][0]["yhat"] == 1


@pytest.mark.asyncio
async def test_sentiment_agent_uses_configured_ml_url() -> None:
    from finsight.agents import sentiment

    post = AsyncMock(return_value={"predictions": [{"label": "positive", "score": 0.8}]})
    settings = Settings(ml_service_url="http://ml:8001")
    state = GraphState(question="q", retrieved_context=[{"text": "Revenue grew."}])
    with patch.object(sentiment, "post_ml", post):
        result = await sentiment.sentiment_node(state, settings)

    assert post.await_args.args[:2] == ("http://ml:8001", "/sentiment/predict")
    assert result["ml_outputs"]["sentiment"]["aggregate"]["positive"] == 0.8


@pytest.mark.asyncio
async def test_sentiment_agent_returns_none_when_service_down() -> None:
    from finsight.agents import sentiment

    state = GraphState(question="q", retrieved_context=[{"text": "Revenue grew."}])
    with patch.object(sentiment, "post_ml", AsyncMock(return_value=None)):
        result = await sentiment.sentiment_node(state, Settings())
    assert result == {"ml_outputs": {"sentiment": None}}


@pytest.mark.asyncio
async def test_forecast_agent_drops_empty_forecasts() -> None:
    from finsight.agents import forecasting

    async def fake_post(base: str, path: str, payload: dict[str, Any], **_: Any) -> Any:
        return {"forecast": [{"yhat": 1}]} if payload["ticker"] == "AAPL" else {"forecast": []}

    with patch.object(forecasting, "post_ml", fake_post):
        result = await forecasting.forecasting_node(
            GraphState(question="Forecast Apple and Microsoft revenue"), Settings()
        )
    assert list(result["ml_outputs"]["forecast"]) == ["AAPL"]


@pytest.mark.asyncio
async def test_post_ml_never_raises_and_trips_breaker() -> None:
    from finsight.agents.ml_client import post_ml
    from finsight.llm.circuit_breaker import _breakers

    _breakers.pop("ml_service", None)
    # Nothing listens on port 9 → connection error on every call.
    for _ in range(6):
        assert await post_ml("http://127.0.0.1:9", "/x", {}, timeout=0.5) is None
    assert _breakers["ml_service"].is_open
    _breakers.pop("ml_service", None)
