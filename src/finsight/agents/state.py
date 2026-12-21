"""Shared typed state for the LangGraph agent graph."""

from __future__ import annotations

from typing import Annotated, Any

from langgraph.graph.message import add_messages
from pydantic import BaseModel


def merge_dicts(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    """Reducer: shallow-merge node updates into ``ml_outputs`` instead of replacing it.

    Each enrichment agent writes only its own key (analyst / sentiment / forecast).
    Without a reducer, whichever node reported last overwrote the others.
    """
    return {**(left or {}), **(right or {})}


class GraphState(BaseModel):
    """Immutable-by-convention typed state threaded through all graph nodes."""

    model_config = {"arbitrary_types_allowed": True}

    # Core
    question: str = ""
    session_id: str | None = None

    # Retrieval
    retrieved_context: list[dict[str, Any]] = []

    # Agent outputs
    draft_answer: str = ""
    ml_outputs: Annotated[dict[str, Any], merge_dicts] = {}
    citations: list[dict[str, str]] = []

    # Critic
    validation_result: str = ""  # "pass" | "fail" | "pending"
    critic_iterations: int = 0
    critic_feedback: str = ""

    # Router
    route: str = "all"  # intent bucket: factual | analysis | forecast | sentiment | all
    tickers: list[str] = []

    # Final
    final_answer: str = ""

    # LangGraph message accumulator (for future tool-calling nodes)
    messages: Annotated[list[Any], add_messages] = []
