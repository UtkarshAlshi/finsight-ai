"""Analyst agent: SQL-based financial ratio analysis."""

from __future__ import annotations

from typing import Any

import structlog
from sqlalchemy import text

from finsight.agents.state import GraphState
from finsight.agents.tickers import extract_tickers
from finsight.config import Settings
from finsight.db import get_engine
from finsight.llm.router import LLMRouter, TaskComplexity

logger = structlog.get_logger()

_ANALYST_SYSTEM = """You are a financial analyst. Given the structured data below,
produce a concise analysis of financial ratios and trends. Be precise and cite figures."""

_FINANCIAL_QUERY = """
    SELECT
        ticker,
        filing_date,
        form_type,
        section,
        text
    FROM document_chunks
    WHERE ticker = ANY(:tickers)
      AND section = 'item_7_mda'
    ORDER BY filing_date DESC
    LIMIT 20
"""


async def analyst_node(state: GraphState, settings: Settings) -> dict[str, Any]:
    """LangGraph node: query structured financials and produce ratio analysis."""
    tickers = extract_tickers(state.question)
    if not tickers:
        logger.debug("analyst.no_tickers_found")
        return {"ml_outputs": {"analyst": None, "analyst_sources": []}}

    rows = await _query_financials(settings, tickers)
    if not rows:
        return {"ml_outputs": {"analyst": None, "analyst_sources": []}}

    sources = [
        f"[{r['ticker']} {r['form_type']} {r['filing_date']}]\n{r['text'][:500]}" for r in rows
    ]
    context = "\n\n".join(sources)
    prompt = (
        f"Financial data for {', '.join(tickers)}:\n\n{context}\n\n"
        f"Question: {state.question}\n\n"
        "Provide ratio analysis with specific numbers:"
    )

    router = LLMRouter(settings)
    client = router.get_client(TaskComplexity.HIGH)
    analysis = await client.generate(prompt, system=_ANALYST_SYSTEM)

    logger.info("analyst.done", tickers=tickers, rows=len(rows))
    # The filing excerpts the analysis was built from travel with it, so the critic
    # can verify the analyst's figures against source text rather than trusting
    # LLM-generated analysis as evidence.
    return {"ml_outputs": {"analyst": analysis, "analyst_sources": sources}}


async def _query_financials(settings: Settings, tickers: list[str]) -> list[dict[str, Any]]:
    try:
        async with get_engine(settings.postgres_dsn).connect() as conn:
            result = await conn.execute(text(_FINANCIAL_QUERY), {"tickers": tickers})
            return [dict(r) for r in result.mappings().all()]
    except Exception as exc:
        logger.warning("analyst.db_error", error=str(exc))
        return []
