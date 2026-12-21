"""Critic agent: checks draft answer groundedness against retrieved context."""

from __future__ import annotations

import json
import re

import structlog

from finsight.agents.state import GraphState
from finsight.config import Settings
from finsight.llm.router import LLMRouter, TaskComplexity

logger = structlog.get_logger()

_MAX_CRITIC_ITERATIONS = 3

_CRITIC_SYSTEM = """You are a strict factual critic for financial analysis.
Your job: decide if the DRAFT ANSWER is grounded in the provided CONTEXT excerpts
(SEC filing text) and SUPPLEMENTARY DATA (numeric model outputs such as forecasts
and sentiment scores).
Rules:
- FAIL if the draft makes any factual claim not supported by the context or supplementary data
- FAIL if the draft contains hedging phrases like "I believe" or "likely"
- PASS only if every factual claim can be traced to the context or supplementary data
- A draft that says the context is insufficient to answer is grounded: PASS it
Reply with exactly one line, either:
PASS
or
FAIL: <one sentence naming the unsupported claim>
"""

_VERDICT_RE = re.compile(r"^\W*(PASS|FAIL)\b[:\s-]*(.*)", re.IGNORECASE | re.DOTALL)


def parse_verdict(raw: str) -> tuple[str, str]:
    """Return (verdict, reason). Anything that is not an explicit PASS is a fail.

    The old check (``"PASS" in raw``) passed replies like "FAIL: this would not PASS".
    """
    m = _VERDICT_RE.match(raw.strip())
    if not m:
        return "fail", raw.strip()[:300]
    verdict = m.group(1).lower()
    reason = m.group(2).strip().splitlines()[0][:300] if m.group(2).strip() else ""
    return verdict, reason


def _context(state: GraphState) -> str:
    texts = [c.get("text", "") for c in state.retrieved_context[:10]]
    texts += list(state.ml_outputs.get("analyst_sources") or [])[:10]
    return "\n---\n".join(t for t in texts if t)


def _supplementary(state: GraphState) -> str:
    """Numeric model outputs only.

    The analyst agent's output is LLM-generated prose, so it is never evidence:
    its source filing excerpts are added to CONTEXT instead (see _context).
    """
    parts: list[str] = []
    for key in ("sentiment", "forecast"):
        value = state.ml_outputs.get(key)
        if value:
            rendered = value if isinstance(value, str) else json.dumps(value, default=str)
            parts.append(f"[{key}]\n{rendered[:2000]}")
    return "\n\n".join(parts) or "(none)"


async def critic_node(state: GraphState, settings: Settings) -> dict[str, object]:
    """LangGraph node: validate groundedness; return pass/fail verdict."""
    if state.critic_iterations >= _MAX_CRITIC_ITERATIONS:
        logger.warning("critic.max_iterations_reached")
        return {"validation_result": "pass", "final_answer": state.draft_answer}

    if not state.draft_answer.strip():
        return {
            "validation_result": "fail",
            "critic_iterations": state.critic_iterations + 1,
            "critic_feedback": "The draft answer was empty.",
        }

    if not state.retrieved_context and not any(state.ml_outputs.values()):
        # Nothing was retrieved, so the draft is the "insufficient context" notice.
        return {
            "validation_result": "pass",
            "critic_iterations": state.critic_iterations + 1,
            "final_answer": state.draft_answer,
        }

    context_str = _context(state) or "(no context retrieved)"

    prompt = (
        f"CONTEXT:\n{context_str}\n\n"
        f"SUPPLEMENTARY DATA:\n{_supplementary(state)}\n\n"
        f"DRAFT ANSWER:\n{state.draft_answer}\n\n"
        "Is the draft grounded? Reply PASS, or FAIL: <reason>."
    )

    router = LLMRouter(settings)
    client = router.get_client(TaskComplexity.LOW)
    verdict_raw = await client.generate(prompt, system=_CRITIC_SYSTEM, max_tokens=120)
    verdict, reason = parse_verdict(verdict_raw)

    logger.info(
        "critic.verdict",
        verdict=verdict,
        iteration=state.critic_iterations + 1,
        reason=reason or None,
    )

    updates: dict[str, object] = {
        "validation_result": verdict,
        "critic_iterations": state.critic_iterations + 1,
        "critic_feedback": reason if verdict == "fail" else "",
    }
    if verdict == "pass":
        updates["final_answer"] = state.draft_answer

    return updates
