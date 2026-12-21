"""Multi-agent LangGraph orchestrator.

Graph topology:
  router → research → enrich [analyst | sentiment | forecasting, in parallel] → synthesise → critic
  critic loops back to synthesise (with its feedback) up to 3 times if groundedness fails.

Why research runs before the enrichment agents: sentiment scores the *retrieved*
excerpts, so running it in parallel with research meant it always saw an empty
context and never produced anything.

The router's intent decides which enrichment agents run, so a plain factual
question does not pay for an analyst LLM call, a forecast and a FinBERT pass.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from functools import partial
from typing import Any, cast

import structlog
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from finsight.agents.analyst import analyst_node
from finsight.agents.critic import _MAX_CRITIC_ITERATIONS, critic_node
from finsight.agents.forecasting import forecasting_node
from finsight.agents.research import research_node
from finsight.agents.sentiment import sentiment_node
from finsight.agents.state import GraphState
from finsight.agents.tickers import extract_tickers
from finsight.config import Settings

logger = structlog.get_logger()

_SYNTHESISE_SYSTEM = """You are a senior financial analyst. Synthesise the inputs below
into a coherent, well-cited answer to the question.
Rules:
- Every figure must come from the CONTEXT excerpts or the SUPPLEMENTARY DATA.
- Cite filing facts inline as [TICKER:section] exactly as they appear in the context headers.
- Label model outputs explicitly, e.g. "(Prophet forecast)" or "(FinBERT sentiment)".
- If the inputs are insufficient, say so plainly. Never invent numbers.
- Output plain text, not markdown."""

_NODE_LABELS = {
    "router": "Classifying question",
    "research": "Retrieving filings and drafting answer",
    "enrich": "Running analysis agents",
    "synthesise": "Synthesising answer",
    "critic": "Checking answer against sources",
}
# Static successor of each node, used to announce the step that is starting.
_NEXT_NODE = {
    "router": "research",
    "research": "enrich",
    "enrich": "synthesise",
    "synthesise": "critic",
}

_FORECAST_KEYWORDS = {"forecast", "predict", "projection", "outlook", "guidance", "estimate"}
_SENTIMENT_KEYWORDS = {"sentiment", "news", "opinion", "analyst rating", "mood", "market reaction"}
_FACTUAL_KEYWORDS = {
    "revenue",
    "earnings",
    "eps",
    "income",
    "profit",
    "loss",
    "cash flow",
    "balance sheet",
    "10-q",
    "10-k",
    "filing",
}

# intent → enrichment agents to run after research
_ROUTE_AGENTS: dict[str, tuple[str, ...]] = {
    "factual": (),
    "analysis": ("analyst",),
    "forecast": ("forecast",),
    "sentiment": ("sentiment",),
    "all": ("analyst", "sentiment", "forecast"),
}

_AgentFn = Callable[[GraphState, Settings], Awaitable[dict[str, Any]]]


def _agent_registry() -> dict[str, _AgentFn]:
    # Looked up at call time so tests can patch the module attributes.
    return {
        "analyst": analyst_node,
        "sentiment": sentiment_node,
        "forecast": forecasting_node,
    }


def _should_loop(state: GraphState) -> str:
    if state.validation_result == "pass":
        return "end"
    if state.critic_iterations >= _MAX_CRITIC_ITERATIONS:
        return "end"
    return "synthesise"


def _classify_intent(question: str) -> str:
    q = question.lower()
    if any(kw in q for kw in _FORECAST_KEYWORDS):
        return "forecast"
    if any(kw in q for kw in _SENTIMENT_KEYWORDS):
        return "sentiment"
    if any(kw in q for kw in _FACTUAL_KEYWORDS):
        return "factual"
    return "analysis"


async def _router_node(state: GraphState, settings: Settings) -> dict[str, Any]:
    """Classify query intent and detect tickers; store the routing decision in state."""
    intent = _classify_intent(state.question)
    tickers = extract_tickers(state.question)
    logger.info(
        "router.classified", intent=intent, tickers=tickers, question_len=len(state.question)
    )
    return {"route": intent, "tickers": tickers}


async def _research_node(state: GraphState, settings: Settings) -> dict[str, Any]:
    # Looked up at call time so tests can patch finsight.agents.graph.research_node.
    return dict(await research_node(state, settings))


async def _enrich_node(state: GraphState, settings: Settings) -> dict[str, Any]:
    """Run the enrichment agents selected by the router, concurrently."""
    wanted = _ROUTE_AGENTS.get(state.route, _ROUTE_AGENTS["all"])
    registry = _agent_registry()
    if not wanted:
        return {"ml_outputs": {}}

    results = await asyncio.gather(
        *[registry[name](state, settings) for name in wanted],
        return_exceptions=True,
    )

    ml_outputs: dict[str, Any] = {}
    for name, result in zip(wanted, results, strict=True):
        if isinstance(result, BaseException):
            logger.warning("enrich_agent.failed", agent=name, error=str(result))
            continue
        # Merge each agent's ml_outputs key-by-key: previously dict.update() on the
        # whole result let the last agent overwrite every other agent's output.
        ml_outputs.update(result.get("ml_outputs", {}))
    return {"ml_outputs": ml_outputs}


def _context_block(state: GraphState, limit: int = 8) -> str:
    parts = []
    for c in state.retrieved_context[:limit]:
        header = f"[{c.get('ticker', '?')}:{c.get('section', '?')} ({c.get('filing_date', '?')})]"
        parts.append(f"{header}\n{c.get('text', '')}")
    # Filing excerpts the analyst agent worked from are sources too.
    parts += list(state.ml_outputs.get("analyst_sources") or [])[:limit]
    return "\n\n---\n\n".join(parts)


def _supplementary_block(ml: dict[str, Any]) -> str:
    parts: list[str] = []
    if ml.get("analyst"):
        parts.append(
            "Financial analysis (analyst agent; UNVERIFIED — use a figure from it only if "
            f"the same figure appears in CONTEXT):\n{ml['analyst']}"
        )
    if ml.get("sentiment"):
        parts.append(
            f"FinBERT sentiment of the excerpts (mean scores): {ml['sentiment'].get('aggregate')}"
        )
    if ml.get("forecast"):
        parts.append(
            "Prophet annual revenue forecast, USD billions:\n"
            + json.dumps(ml["forecast"], default=str)
        )
    return "\n\n".join(parts)


async def _synthesise_node(state: GraphState, settings: Settings) -> dict[str, Any]:
    """Synthesise all agent outputs into a final draft answer."""
    from finsight.llm.router import LLMRouter, TaskComplexity

    supplementary = _supplementary_block(state.ml_outputs)

    # Fast path: research already produced a grounded draft and there is nothing
    # to add — a second premium LLM call would only paraphrase it.
    if not supplementary and not state.critic_feedback:
        return {"draft_answer": state.draft_answer}
    if not state.retrieved_context and not supplementary:
        return {"draft_answer": state.draft_answer}

    parts = [
        f"QUESTION:\n{state.question}",
        f"CONTEXT:\n{_context_block(state) or '(none)'}",
        f"RESEARCH DRAFT:\n{state.draft_answer}",
    ]
    if supplementary:
        parts.append(f"SUPPLEMENTARY DATA:\n{supplementary}")
    if state.critic_feedback:
        parts.append(
            "A fact-checker REJECTED the previous answer for this reason:\n"
            f"{state.critic_feedback}\n"
            "Remove or correct every claim that is not directly supported."
        )

    prompt = "\n\n".join(parts) + "\n\nSynthesised answer:"
    router = LLMRouter(settings)
    client = router.get_client(TaskComplexity.HIGH)
    draft = await client.generate(prompt, system=_SYNTHESISE_SYSTEM)
    return {"draft_answer": draft}


def build_graph(settings: Settings) -> CompiledStateGraph:
    """Build and compile the multi-agent LangGraph."""
    graph = StateGraph(GraphState)

    graph.add_node("router", partial(_router_node, settings=settings))
    graph.add_node("research", partial(_research_node, settings=settings))
    graph.add_node("enrich", partial(_enrich_node, settings=settings))
    graph.add_node("synthesise", partial(_synthesise_node, settings=settings))
    graph.add_node("critic", partial(critic_node, settings=settings))

    graph.set_entry_point("router")
    graph.add_edge("router", "research")
    graph.add_edge("research", "enrich")
    graph.add_edge("enrich", "synthesise")
    graph.add_edge("synthesise", "critic")
    graph.add_conditional_edges(
        "critic",
        _should_loop,
        {"end": END, "synthesise": "synthesise"},
    )

    return graph.compile()


_COMPILED: dict[int, tuple[Settings, CompiledStateGraph]] = {}


def _get_graph(settings: Settings) -> CompiledStateGraph:
    """Compile the graph once per Settings object instead of on every request."""
    cached = _COMPILED.get(id(settings))
    # Keep a reference to the Settings and compare identity: a bare id() can be
    # reused by a new object once the old one is garbage-collected.
    if cached is None or cached[0] is not settings:
        cached = (settings, build_graph(settings))
        _COMPILED[id(settings)] = cached
    return cached[1]


async def run_query(question: str, settings: Settings, session_id: str | None = None) -> GraphState:
    """Run the full multi-agent graph for a question; return final state."""
    compiled = _get_graph(settings)
    initial = GraphState(question=question, session_id=session_id)
    result = await compiled.ainvoke(initial.model_dump())
    return GraphState(**result)


async def run_query_events(
    question: str, settings: Settings, session_id: str | None = None
) -> AsyncIterator[tuple[str, Any]]:
    """Run the graph, yielding ``("progress", label)`` per node and ``("final", GraphState)``.

    Lets the SSE endpoint show what the pipeline is doing during the ~45 s a
    CPU-only query takes, instead of a silent spinner.
    """
    compiled = _get_graph(settings)
    initial = GraphState(question=question, session_id=session_id)
    final: dict[str, Any] = initial.model_dump()
    yield "progress", {"node": "router", "label": _NODE_LABELS["router"]}
    async for mode, raw in compiled.astream(final, stream_mode=["updates", "values"]):
        chunk = cast(dict[str, Any], raw)
        if mode == "values":
            final = chunk
            continue
        for node, update in chunk.items():
            nxt = _NEXT_NODE.get(node)
            if node == "critic" and (update or {}).get("validation_result") == "fail":
                if int((update or {}).get("critic_iterations", 0)) < _MAX_CRITIC_ITERATIONS:
                    yield "progress", {"node": "synthesise", "label": "Revising answer"}
            elif nxt:
                yield "progress", {"node": nxt, "label": _NODE_LABELS[nxt]}
    yield "final", GraphState(**final)


async def stream_query(
    question: str, settings: Settings, session_id: str | None = None
) -> AsyncIterator[str]:
    """Stream the final answer in chunks once the graph completes."""
    from finsight.llm.guardrails import FINANCIAL_DISCLAIMER

    final_state = await run_query(question, settings, session_id)
    answer = final_state.final_answer or final_state.draft_answer

    chunk_size = 20
    for i in range(0, len(answer), chunk_size):
        yield answer[i : i + chunk_size]

    yield FINANCIAL_DISCLAIMER
