"""RAGAS evaluation runner.

Loads eval questions, runs them through the graph (or a mock), scores with
RAGAS faithfulness + answer_relevancy, and writes results to JSON.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger()

_DATASET_PATH = Path(__file__).parent / "datasets" / "eval_questions.json"
_RESULTS_DIR = Path(__file__).parent / "results"


def _load_dataset() -> list[dict[str, Any]]:
    with _DATASET_PATH.open() as f:
        return json.load(f)  # type: ignore[no-any-return]


def _ragas_models(settings: Any) -> tuple[Any, Any] | None:
    """Judge LLM + embeddings for RAGAS, matching the configured provider.

    RAGAS defaults to OpenAI for both. With a Groq-only setup (the README's
    recommended free path) every score silently came back as 0.0. The LLM now
    follows the app's provider and embeddings use the local sentence-transformer.
    """
    try:
        from langchain_core.embeddings import Embeddings
        from langchain_openai import ChatOpenAI
        from ragas.embeddings import LangchainEmbeddingsWrapper  # type: ignore[import-untyped]
        from ragas.llms import LangchainLLMWrapper  # type: ignore[import-untyped]

        from finsight.rag.embeddings import get_embedder
    except Exception as exc:  # pragma: no cover - optional deps
        logger.warning("ragas.models_unavailable", error=str(exc))
        return None

    if settings.groq_api_key is not None:
        chat = ChatOpenAI(
            model=settings.llm_groq_cheap_model,
            api_key=settings.groq_api_key.get_secret_value(),
            base_url="https://api.groq.com/openai/v1",
            temperature=0,
        )
    elif settings.openai_api_key.get_secret_value():
        chat = ChatOpenAI(
            model=settings.llm_cheap_model,
            api_key=settings.openai_api_key.get_secret_value(),
            temperature=0,
        )
    else:
        logger.warning("ragas.no_llm_key")
        return None

    model_name = settings.embedding_model

    class _LocalEmbeddings(Embeddings):
        # Loaded on first use (shared, cached) — not when the wrapper is built.
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            vecs = get_embedder(model_name).encode(texts, normalize_embeddings=True)
            return [list(map(float, v)) for v in vecs]

        def embed_query(self, text: str) -> list[float]:
            vec = get_embedder(model_name).encode(text, normalize_embeddings=True)
            return list(map(float, vec))

    return LangchainLLMWrapper(chat), LangchainEmbeddingsWrapper(_LocalEmbeddings())


def _ragas_score(
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str,
    models: tuple[Any, Any] | None = None,
) -> dict[str, float]:
    """Compute RAGAS metrics. Falls back to 0.0 if RAGAS or a judge LLM is unavailable."""
    if not answer or models is None:
        return {"faithfulness": 0.0, "answer_relevancy": 0.0}
    try:
        from datasets import Dataset  # type: ignore[import-untyped]
        from ragas import evaluate  # type: ignore[import-untyped]
        from ragas.metrics import answer_relevancy, faithfulness  # type: ignore[import-untyped]

        llm, embeddings = models
        data = {
            "question": [question],
            "answer": [answer],
            "contexts": [contexts or [""]],
            "ground_truth": [ground_truth],
        }
        dataset = Dataset.from_dict(data)
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy],
            llm=llm,
            embeddings=embeddings,
            show_progress=False,
        )
        df = result.to_pandas()

        def _f(col: str) -> float:
            val = float(df[col].iloc[0])
            return 0.0 if val != val else round(val, 4)  # NaN → 0.0

        return {"faithfulness": _f("faithfulness"), "answer_relevancy": _f("answer_relevancy")}
    except Exception as exc:
        logger.warning("ragas.unavailable", error=str(exc))
        return {"faithfulness": 0.0, "answer_relevancy": 0.0}


async def _run_single(
    item: dict[str, Any],
    settings: Any,
    models: tuple[Any, Any] | None = None,
    with_judge: bool = False,
) -> dict[str, Any]:
    from finsight.agents.graph import run_query

    question = item["question"]
    ground_truth = item["ground_truth"]

    start = time.perf_counter()
    try:
        state = await run_query(question, settings)
        answer = state.final_answer or state.draft_answer
        contexts = [c.get("text", "") for c in state.retrieved_context[:5]]
    except Exception as exc:
        logger.warning("eval.query_failed", id=item["id"], error=str(exc))
        answer = ""
        contexts = []
    elapsed = time.perf_counter() - start

    # RAGAS' evaluate() is synchronous and runs its own event loop: keep it off ours.
    scores: dict[str, Any] = await asyncio.to_thread(
        _ragas_score, question, answer, contexts, ground_truth, models
    )
    if with_judge:
        from finsight.eval.judge import judge_answer

        judge = await judge_answer(question, answer, ground_truth, settings)
        scores = {**scores, "judge": judge}

    return {
        "id": item["id"],
        "question": question,
        "answer": answer,
        "ground_truth": ground_truth,
        "contexts_count": len(contexts),
        "latency_seconds": round(elapsed, 3),
        **scores,
    }


async def run_eval(
    settings: Any,
    max_questions: int | None = None,
    concurrency: int = 5,
    *,
    tickers: list[str] | None = None,
    with_judge: bool = False,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Run evaluation suite; return summary dict.

    ``tickers`` restricts the dataset to questions about those tickers — useful
    because Phase 1 only ingests AAPL + MSFT, and questions about un-ingested
    companies can only score zero.
    """
    dataset = _load_dataset()
    if tickers:
        wanted = {t.upper() for t in tickers}
        dataset = [d for d in dataset if wanted.intersection(d.get("tickers", []))]
    if max_questions is not None:
        dataset = dataset[:max_questions]

    models = await asyncio.to_thread(_ragas_models, settings) if dataset else None
    sem = asyncio.Semaphore(concurrency)

    async def _bounded(item: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            return await _run_single(item, settings, models, with_judge)

    logger.info("eval.start", questions=len(dataset))
    results = await asyncio.gather(*[_bounded(item) for item in dataset])

    answered = [r for r in results if r["answer"]]
    avg_faith = sum(r["faithfulness"] for r in answered) / len(answered) if answered else 0.0
    avg_rel = sum(r["answer_relevancy"] for r in answered) / len(answered) if answered else 0.0

    summary: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "total": len(dataset),
        "answered": len(answered),
        "avg_faithfulness": round(avg_faith, 4),
        "avg_answer_relevancy": round(avg_rel, 4),
        "ragas_enabled": models is not None,
        "results": list(results),
    }
    if with_judge:
        judged = [r["judge"] for r in answered if "judge" in r]
        for key in ("accuracy", "completeness", "citations", "composite"):
            vals = [float(j.get(key, 0)) for j in judged]
            summary[f"avg_judge_{key}"] = round(sum(vals) / len(vals), 4) if vals else 0.0

    out_dir = results_dir or _RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    out_path = out_dir / f"eval_{ts}.json"
    with out_path.open("w") as f:
        json.dump(summary, f, indent=2)

    summary["output_path"] = str(out_path)
    logger.info(
        "eval.done",
        answered=len(answered),
        faithfulness=round(avg_faith, 4),
        relevancy=round(avg_rel, 4),
        output=str(out_path),
    )
    return summary


if __name__ == "__main__":
    from finsight.config import get_settings

    asyncio.run(run_eval(get_settings()))
