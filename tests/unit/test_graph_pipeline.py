"""Graph-level tests: agent ordering, ml_outputs merging, routing and the critic loop.

These cover bugs where every node worked in isolation but the wiring was wrong:
- enrichment agents overwrote each other's ml_outputs (only the last survived)
- sentiment ran in parallel with research and so never saw any retrieved context
- the critic loop re-ran synthesis with an identical prompt (no feedback)
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from finsight.agents.state import GraphState, merge_dicts
from finsight.config import Settings

_CHUNKS = [
    {
        "chunk_id": "c1",
        "ticker": "AAPL",
        "section": "item_7_mda",
        "filing_date": "2025-10-31",
        "accession_number": "0000320193-25-000079",
        "text": "Total net sales were $416,161 million in fiscal 2025.",
    }
]


async def _fake_research(state: GraphState, settings: Settings) -> dict[str, Any]:
    return {
        "retrieved_context": _CHUNKS,
        "draft_answer": "Net sales were $416,161M [AAPL:item_7_mda].",
        "citations": [{"ticker": "AAPL", "section": "item_7_mda"}],
    }


def _llm(generate: AsyncMock) -> MagicMock:
    router = MagicMock()
    router.return_value.get_client.return_value.generate = generate
    return router


def test_merge_dicts_reducer() -> None:
    assert merge_dicts({"a": 1}, {"b": 2}) == {"a": 1, "b": 2}
    assert merge_dicts(None, {"b": 2}) == {"b": 2}
    assert merge_dicts({"a": 1}, None) == {"a": 1}


@pytest.mark.asyncio
async def test_all_enrichment_outputs_survive_and_sentiment_sees_context() -> None:
    from finsight.agents import graph

    seen_context: list[int] = []

    async def fake_sentiment(state: GraphState, settings: Settings) -> dict[str, Any]:
        seen_context.append(len(state.retrieved_context))
        return {"ml_outputs": {"sentiment": {"aggregate": {"positive": 0.9}}}}

    async def fake_analyst(state: GraphState, settings: Settings) -> dict[str, Any]:
        return {"ml_outputs": {"analyst": "Gross margin 46%."}}

    async def fake_forecast(state: GraphState, settings: Settings) -> dict[str, Any]:
        return {"ml_outputs": {"forecast": {"AAPL": {"forecast": [1]}}}}

    generate = AsyncMock(side_effect=["Synthesised answer.", "PASS"])
    settings = Settings()
    with (
        patch.object(graph, "research_node", _fake_research),
        patch.object(graph, "sentiment_node", fake_sentiment),
        patch.object(graph, "analyst_node", fake_analyst),
        patch.object(graph, "forecasting_node", fake_forecast),
        patch.object(graph, "_classify_intent", return_value="all"),
        patch("finsight.llm.router.LLMRouter", _llm(generate)),
        patch("finsight.agents.critic.LLMRouter", _llm(generate)),
    ):
        state = await graph.run_query("Tell me about AAPL", settings)

    # Every agent's output is kept (previously only the last one survived)...
    assert set(state.ml_outputs) == {"analyst", "sentiment", "forecast"}
    # ...and sentiment ran after research, with the retrieved chunks available.
    assert seen_context == [1]
    assert state.final_answer == "Synthesised answer."
    assert state.validation_result == "pass"


@pytest.mark.asyncio
async def test_factual_route_skips_enrichment_and_extra_synthesis() -> None:
    from finsight.agents import graph

    analyst = AsyncMock()
    critic_generate = AsyncMock(return_value="PASS")
    synth_generate = AsyncMock()
    settings = Settings()
    with (
        patch.object(graph, "research_node", _fake_research),
        patch.object(graph, "analyst_node", analyst),
        patch("finsight.llm.router.LLMRouter", _llm(synth_generate)),
        patch("finsight.agents.critic.LLMRouter", _llm(critic_generate)),
    ):
        state = await graph.run_query("What was Apple's revenue in fiscal 2025?", settings)

    assert state.route == "factual"
    assert state.tickers == ["AAPL"]
    analyst.assert_not_called()
    # Research draft passes straight through: no second premium LLM call.
    synth_generate.assert_not_called()
    assert state.final_answer.startswith("Net sales were")


@pytest.mark.asyncio
async def test_critic_feedback_reaches_synthesis_retry() -> None:
    from finsight.agents import graph

    critic_generate = AsyncMock(side_effect=["FAIL: the 12% growth figure is unsupported", "PASS"])
    synth_generate = AsyncMock(return_value="Corrected answer.")
    settings = Settings()
    with (
        patch.object(graph, "research_node", _fake_research),
        patch("finsight.llm.router.LLMRouter", _llm(synth_generate)),
        patch("finsight.agents.critic.LLMRouter", _llm(critic_generate)),
    ):
        state = await graph.run_query("What was Apple's revenue?", settings)

    assert critic_generate.await_count == 2
    synth_generate.assert_awaited_once()
    retry_prompt = synth_generate.await_args.args[0]
    assert "12% growth figure is unsupported" in retry_prompt
    assert "Total net sales were $416,161 million" in retry_prompt  # context is included
    assert state.final_answer == "Corrected answer."


@pytest.mark.asyncio
async def test_critic_loop_ends_ungrounded_after_max_iterations() -> None:
    from finsight.agents import graph

    critic_generate = AsyncMock(return_value="FAIL: unsupported")
    synth_generate = AsyncMock(return_value="Still wrong.")
    with (
        patch.object(graph, "research_node", _fake_research),
        patch("finsight.llm.router.LLMRouter", _llm(synth_generate)),
        patch("finsight.agents.critic.LLMRouter", _llm(critic_generate)),
    ):
        state = await graph.run_query("What was Apple's revenue?", Settings())

    assert state.critic_iterations == 3
    assert state.final_answer == ""  # never validated
    assert state.draft_answer == "Still wrong."


@pytest.mark.asyncio
async def test_run_query_events_reports_progress_then_final() -> None:
    from finsight.agents import graph

    with (
        patch.object(graph, "research_node", _fake_research),
        patch("finsight.agents.critic.LLMRouter", _llm(AsyncMock(return_value="PASS"))),
    ):
        events = [e async for e in graph.run_query_events("Apple revenue 2025?", Settings())]

    kinds = [k for k, _ in events]
    assert kinds[-1] == "final"
    labels = [v["node"] for k, v in events if k == "progress"]
    assert labels == ["router", "research", "enrich", "synthesise", "critic"]
    assert isinstance(events[-1][1], GraphState)


@pytest.mark.asyncio
async def test_enrich_agent_failure_does_not_break_others() -> None:
    from finsight.agents import graph

    async def boom(state: GraphState, settings: Settings) -> dict[str, Any]:
        raise RuntimeError("ml down")

    async def ok(state: GraphState, settings: Settings) -> dict[str, Any]:
        return {"ml_outputs": {"analyst": "fine"}}

    with (
        patch.object(graph, "analyst_node", ok),
        patch.object(graph, "sentiment_node", boom),
        patch.object(graph, "forecasting_node", boom),
    ):
        result = await graph._enrich_node(GraphState(question="q", route="all"), Settings())
    assert result == {"ml_outputs": {"analyst": "fine"}}


@pytest.mark.parametrize(
    ("raw", "verdict"),
    [
        ("PASS", "pass"),
        ("pass.", "pass"),
        ("FAIL: claim X is unsupported", "fail"),
        ("FAIL: this would not PASS review", "fail"),  # old `"PASS" in raw` check passed this
        ("I think it is fine", "fail"),
    ],
)
def test_parse_verdict(raw: str, verdict: str) -> None:
    from finsight.agents.critic import parse_verdict

    assert parse_verdict(raw)[0] == verdict


def test_parse_verdict_extracts_reason() -> None:
    from finsight.agents.critic import parse_verdict

    assert parse_verdict("FAIL: the 12% figure") == ("fail", "the 12% figure")


@pytest.mark.asyncio
async def test_research_node_skips_llm_without_context() -> None:
    from finsight.agents.research import NO_CONTEXT_ANSWER, research_node

    with (
        patch("finsight.agents.research.HybridRetriever") as retriever,
        patch("finsight.agents.research.LLMRouter") as router,
    ):
        retriever.return_value.retrieve = AsyncMock(return_value=[])
        result = await research_node(GraphState(question="q"), Settings())

    router.assert_not_called()
    assert result["draft_answer"] == NO_CONTEXT_ANSWER


@pytest.mark.asyncio
async def test_research_node_filters_by_single_ticker() -> None:
    from finsight.agents.research import research_node

    with (
        patch("finsight.agents.research.HybridRetriever") as retriever,
        patch("finsight.agents.research.LLMRouter") as router,
    ):
        retriever.return_value.retrieve = AsyncMock(return_value=_CHUNKS)
        router.return_value.get_client.return_value.generate = AsyncMock(return_value="A")
        await research_node(GraphState(question="q", tickers=["AAPL"]), Settings())

    retriever.return_value.retrieve.assert_awaited_once_with("q", ticker="AAPL")


@pytest.mark.asyncio
async def test_critic_uses_analyst_sources_not_analyst_prose_as_evidence() -> None:
    from finsight.agents.critic import critic_node

    generate = AsyncMock(return_value="PASS")
    state = GraphState(
        question="q",
        draft_answer="Gross margin was 46.2%.",
        retrieved_context=[{"text": "Net sales were $416B."}],
        ml_outputs={
            "analyst": "INVENTED: operating margin 99%",
            "analyst_sources": ["[AAPL 10-K 2025-10-31]\nGross margin was 46.2%."],
            "forecast": {"AAPL": {"forecast": [1]}},
        },
    )
    with patch("finsight.agents.critic.LLMRouter", _llm(generate)):
        await critic_node(state, Settings())

    prompt = generate.await_args.args[0]
    assert "INVENTED" not in prompt  # generated analysis is not evidence
    assert "Gross margin was 46.2%." in prompt.split("SUPPLEMENTARY DATA")[0]
    assert "[forecast]" in prompt


@pytest.mark.asyncio
async def test_synthesis_marks_analyst_unverified_and_includes_its_sources() -> None:
    from finsight.agents.graph import _synthesise_node

    generate = AsyncMock(return_value="answer")
    state = GraphState(
        question="q",
        draft_answer="draft",
        ml_outputs={"analyst": "analysis text", "analyst_sources": ["SOURCE ROW"]},
    )
    with patch("finsight.llm.router.LLMRouter", _llm(generate)):
        await _synthesise_node(state, Settings())
    prompt = generate.await_args.args[0]
    assert "UNVERIFIED" in prompt
    assert "SOURCE ROW" in prompt.split("RESEARCH DRAFT")[0]
