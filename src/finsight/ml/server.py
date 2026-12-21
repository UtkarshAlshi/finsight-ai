"""Unified ML service server — mounts sentiment, forecast, anomaly sub-apps.

Routes:  /sentiment/predict   /forecast/forecast   /anomaly/detect   /health
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from finsight.ml.anomaly_service import create_anomaly_app
from finsight.ml.forecast_service import create_forecast_app
from finsight.ml.sentiment_service import _load_model, create_sentiment_app


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Starlette does not run the lifespan of *mounted* sub-apps, so the sentiment
    # app's own model warm-up never ran here and the first /sentiment/predict call
    # paid the FinBERT load (well past the agent's 15 s timeout). Warm it here.
    await asyncio.to_thread(_load_model)
    yield


def create_ml_app() -> FastAPI:
    app = FastAPI(title="FinSight ML Services", version="1.0.0", lifespan=_lifespan)

    app.mount("/sentiment", create_sentiment_app())
    app.mount("/forecast", create_forecast_app())
    app.mount("/anomaly", create_anomaly_app())

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


ml_app = create_ml_app()

if __name__ == "__main__":
    uvicorn.run("finsight.ml.server:ml_app", host="0.0.0.0", port=8001, reload=False)
