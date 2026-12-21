"""POST /query endpoint with SSE streaming, rate limiting and semantic caching."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import structlog
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from finsight.agents.graph import run_query, run_query_events
from finsight.agents.state import GraphState
from finsight.api.deps import Services, cache_get, cache_set, enforce_rate_limit, get_services
from finsight.errors import FinSightError
from finsight.llm.guardrails import FINANCIAL_DISCLAIMER, append_disclaimer, apply_all

logger = structlog.get_logger()
router = APIRouter()

_STREAM_CHUNK = 20


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=128)
    stream: bool = True


class QueryResponse(BaseModel):
    answer: str
    citations: list[dict[str, str]] = []
    session_id: str | None = None
    grounded: bool = False
    route: str = ""
    cached: bool = False


def _payload(state: GraphState) -> dict[str, Any]:
    """The cacheable part of a response (answer without disclaimer)."""
    return {
        "answer": state.final_answer or state.draft_answer,
        "citations": state.citations,
        # final_answer is only set when the critic passed the draft.
        "grounded": bool(state.final_answer),
        "route": state.route,
    }


def _cacheable(state: GraphState) -> bool:
    # Never cache an answer the critic rejected or one with no sources behind it.
    return bool(state.final_answer) and bool(state.retrieved_context)


@router.post("/query", response_model=None, dependencies=[Depends(enforce_rate_limit)])
async def query(
    request_body: QueryRequest,
    http_request: Request,
) -> StreamingResponse | QueryResponse:
    """Run the multi-agent graph and return an answer. Streams SSE when stream=True."""
    services = get_services(http_request)

    # Guardrails on input (raises GuardrailError → 422 before any work is done)
    safe_question = apply_all(request_body.question)
    cached = await cache_get(services, safe_question)

    if request_body.stream:
        return StreamingResponse(
            _sse_stream(safe_question, services, request_body.session_id, cached),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    if cached is None:
        final_state = await run_query(safe_question, services.settings, request_body.session_id)
        payload = _payload(final_state)
        if _cacheable(final_state):
            await cache_set(services, safe_question, payload)
    else:
        payload = cached

    return QueryResponse(
        answer=append_disclaimer(payload["answer"]),
        citations=payload.get("citations", []),
        session_id=request_body.session_id,
        grounded=bool(payload.get("grounded")),
        route=str(payload.get("route", "")),
        cached=cached is not None,
    )


def _event(data: dict[str, Any] | str) -> str:
    body = data if isinstance(data, str) else json.dumps(data)
    return f"data: {body}\n\n"


async def _sse_stream(
    question: str,
    services: Services,
    session_id: str | None,
    cached: dict[str, Any] | None,
) -> AsyncIterator[str]:
    """SSE protocol (one JSON object per ``data:`` line):

    {"progress": {"node", "label"}}   pipeline step starting (not sent for cache hits)
    {"token": "..."}                  answer text, in order
    {"done": true, "citations": [...], "grounded": bool, "route": str, "cached": bool}
    {"error": "..."}                  terminal error
    [DONE]                            end of stream
    """
    try:
        if cached is not None:
            payload = cached
        else:
            final_state: GraphState | None = None
            async for kind, value in run_query_events(question, services.settings, session_id):
                if kind == "progress":
                    yield _event({"progress": value})
                elif kind == "final":
                    final_state = value
            assert final_state is not None
            payload = _payload(final_state)
            if _cacheable(final_state):
                await cache_set(services, question, payload)

        answer: str = payload["answer"]
        for i in range(0, len(answer), _STREAM_CHUNK):
            yield _event({"token": answer[i : i + _STREAM_CHUNK]})
        yield _event({"token": FINANCIAL_DISCLAIMER})
        yield _event(
            {
                "done": True,
                "citations": payload.get("citations", []),
                "grounded": bool(payload.get("grounded")),
                "route": payload.get("route", ""),
                "cached": cached is not None,
            }
        )
        yield _event("[DONE]")

    except FinSightError as exc:
        logger.error("query.stream_error", error_code=exc.error_code, error=exc.message)
        yield _event({"error": exc.message, "code": exc.error_code})
        yield _event("[DONE]")
    except Exception as exc:
        # Don't leak internal exception text (DSNs, hostnames) to clients.
        logger.exception("query.stream_error", error=str(exc))
        yield _event({"error": "Internal error while answering the question.", "code": "internal"})
        yield _event("[DONE]")
