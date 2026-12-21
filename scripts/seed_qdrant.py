"""Seed Qdrant + Postgres with SEC filings for the configured tickers (SEC_TICKERS).

Usage:
    uv run python scripts/seed_qdrant.py
    uv run python scripts/seed_qdrant.py --ticker AAPL --ticker MSFT
    uv run python scripts/seed_qdrant.py --dry-run
    uv run python scripts/seed_qdrant.py --reset   # wipes data/raw, Qdrant, Postgres chunks
"""

import asyncio
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import aiohttp
import structlog
import typer

logger = structlog.get_logger()


def _default_tickers() -> list[str]:
    """SEC_TICKERS from the environment/.env (README: Phase 1 seeds AAPL + MSFT)."""
    from finsight.config import get_settings

    return get_settings().ticker_list


# Known-good AAPL 10-K URL used to verify SEC archive access before the main loop.
_SEC_PROBE_URL = (
    "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm"
)

app = typer.Typer()


@app.command()
def main(
    tickers: list[str] = typer.Option(
        None, "--ticker", "-t", help="Ticker(s) to ingest. Default: SEC_TICKERS."
    ),
    dry_run: bool = typer.Option(False, "--dry-run"),
    reset: bool = typer.Option(
        False, "--reset", help="Clear all stored filings and re-ingest from scratch."
    ),
) -> None:
    """Download SEC filings and ingest them into Qdrant + Postgres."""
    asyncio.run(_seed(tickers or _default_tickers(), dry_run, reset))


async def _verify_sec_access(user_agent: str) -> None:
    """Hit a known-good EDGAR URL to confirm the URL pattern and User-Agent are accepted."""
    headers = {"User-Agent": user_agent}
    async with (
        aiohttp.ClientSession() as session,
        session.get(
            _SEC_PROBE_URL,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=30),
        ) as resp,
    ):
        logger.info("seed.sec_probe", url=_SEC_PROBE_URL, status=resp.status)
        if resp.status != 200:
            raise SystemExit(
                f"SEC archive probe returned HTTP {resp.status} — "
                "URL pattern or User-Agent rejected. Aborting before fetching tickers."
            )


async def _reset_stores(settings: object) -> None:
    """Delete data/raw marker files, drop the Qdrant collection, recreate Postgres chunks."""
    from finsight.config import Settings
    from finsight.db import reset_schema
    from finsight.rag.stores import PostgresStore, QdrantStore

    assert isinstance(settings, Settings)

    raw_dir = Path("data/raw")
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
        logger.info("seed.reset.raw_deleted", path=str(raw_dir))
    raw_dir.mkdir(parents=True, exist_ok=True)

    # The collection is recreated by the ingest pipeline with the embedding
    # model's real vector size, so only delete it here.
    await QdrantStore(settings).delete_collection()

    await reset_schema(PostgresStore(settings).engine)
    logger.info("seed.reset.postgres_recreated")


async def _seed(tickers: list[str], dry_run: bool, reset: bool) -> None:
    from finsight.config import get_settings
    from finsight.ingestion.pipeline import ingest_tickers

    settings = get_settings()
    logger.info("seed.start", tickers=tickers, dry_run=dry_run, reset=reset)

    await _verify_sec_access(settings.sec_edgar_user_agent)

    if reset and not dry_run:
        logger.info("seed.reset.start")
        await _reset_stores(settings)
        logger.info("seed.reset.done")

    results = await ingest_tickers(tickers, settings, dry_run=dry_run)

    print("\nticker  fetched  ingested  failed")
    for r in results:
        print(f"{r.ticker:<7} {r.fetched:>7}  {r.ingested:>8}  {r.failed:>6}")
        for err in r.errors:
            print(f"        ! {err}")
    logger.info("seed.complete", total_tickers=len(tickers))
    if any(r.errors for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    app()
