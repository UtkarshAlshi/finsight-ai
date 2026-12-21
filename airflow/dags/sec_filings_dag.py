"""Airflow DAG: daily SEC EDGAR ingestion (fetch → chunk → embed → upsert) per ticker.

Previously the task only *fetched* filings and returned a count: nothing was
embedded or stored, and because filings are only marked ingested after a full
ingest, the same filings were re-downloaded every day.
"""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from airflow.decorators import dag, task  # type: ignore[import-untyped]

_SRC = str(Path(__file__).resolve().parent.parent.parent / "src")

DEFAULT_ARGS = {
    "owner": "finsight",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
}


@dag(
    dag_id="sec_filings_ingest",
    description="Daily SEC EDGAR ingestion — latest 10-K and last 4 10-Qs per ticker",
    schedule="0 6 * * *",  # 6 AM UTC daily
    start_date=datetime(2024, 1, 1),
    catchup=False,
    default_args=DEFAULT_ARGS,
    max_active_tasks=2,  # embedding is CPU-heavy; stay within EDGAR fair use
    tags=["ingestion", "sec", "edgar"],
)
def sec_filings_dag() -> None:
    @task()
    def get_tickers() -> list[str]:
        if _SRC not in sys.path:
            sys.path.insert(0, _SRC)
        from finsight.config import get_settings

        return get_settings().ticker_list

    @task()
    def ingest_ticker(ticker: str) -> dict[str, Any]:
        """Fetch new filings for one ticker and ingest them; fail the task on errors."""
        if _SRC not in sys.path:
            sys.path.insert(0, _SRC)
        from dataclasses import asdict

        from finsight.config import get_settings
        from finsight.ingestion.pipeline import ingest_tickers

        (result,) = asyncio.run(ingest_tickers([ticker], get_settings()))
        if result.errors:
            # Raise so Airflow retries; successfully ingested filings are skipped next time.
            raise RuntimeError(f"{ticker}: {len(result.errors)} error(s): {result.errors[:3]}")
        return asdict(result)

    ingest_ticker.expand(ticker=get_tickers())


sec_filings_dag()
