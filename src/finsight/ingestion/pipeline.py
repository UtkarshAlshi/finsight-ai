"""End-to-end ingestion for a list of tickers: fetch → chunk → embed → upsert → mark.

Shared by ``scripts/seed_qdrant.py``, the ``POST /admin/ingest`` endpoint and the
Airflow DAG, so they cannot drift apart. (The DAG used to fetch filings and stop
there: nothing was ever embedded or stored.)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import structlog

from finsight.config import Settings
from finsight.ingestion.sec_edgar import SecEdgarFetcher

logger = structlog.get_logger()


@dataclass
class TickerResult:
    ticker: str
    fetched: int = 0
    ingested: int = 0
    failed: int = 0
    errors: list[str] = field(default_factory=list)


async def ingest_tickers(
    tickers: list[str],
    settings: Settings,
    *,
    dry_run: bool = False,
) -> list[TickerResult]:
    """Ingest the latest 10-K + 10-Qs for each ticker; return per-ticker results.

    Idempotent: filings already marked as ingested are skipped by the fetcher.
    A filing is only marked once chunk → embed → upsert fully succeeded.
    """
    from finsight.rag.ingest import ingest_documents  # heavy import (torch); defer

    fetcher = SecEdgarFetcher(settings)
    results: list[TickerResult] = []

    for ticker in tickers:
        result = TickerResult(ticker=ticker.upper())
        results.append(result)
        try:
            filings = await fetcher.fetch_latest_filings(result.ticker)
        except Exception as exc:
            logger.error("ingest.fetch_failed", ticker=result.ticker, error=str(exc))
            result.errors.append(f"fetch: {exc}")
            continue

        result.fetched = len(filings)
        if dry_run:
            continue

        for filing in filings:
            try:
                await ingest_documents([filing], settings)
                fetcher.mark_ingested(filing)
                result.ingested += 1
                logger.info(
                    "ingest.filing_done", ticker=filing.ticker, accession=filing.accession_number
                )
            except Exception as exc:
                result.failed += 1
                result.errors.append(f"{filing.accession_number}: {exc}")
                logger.error(
                    "ingest.filing_failed",
                    ticker=filing.ticker,
                    accession=filing.accession_number,
                    error=str(exc),
                )

        logger.info(
            "ingest.ticker_done",
            ticker=result.ticker,
            fetched=result.fetched,
            ingested=result.ingested,
            failed=result.failed,
        )
    return results
