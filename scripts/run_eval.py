"""Run the evaluation suite (RAGAS + optional LLM judge) and write a markdown report.

The previous version imported ``finsight.eval.llm_judge.run_llm_judge`` and
``ragas_runner.run_ragas`` — neither exists — so ``make eval`` always crashed.

Usage:
    uv run python scripts/run_eval.py                       # all questions
    uv run python scripts/run_eval.py -n 10 --judge         # first 10, with LLM judge
    uv run python scripts/run_eval.py --ticker AAPL --ticker MSFT   # only ingested tickers
"""

import asyncio
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import typer

app = typer.Typer()


@app.command()
def main(
    output_dir: Path = typer.Option(Path("docs/eval_reports"), "--output", "-o"),
    max_questions: int = typer.Option(None, "--max-questions", "-n"),
    tickers: list[str] = typer.Option(None, "--ticker", "-t"),
    judge: bool = typer.Option(False, "--judge", help="Also score answers with the LLM judge."),
    concurrency: int = typer.Option(2, "--concurrency", "-c"),
    min_answer_rate: float = typer.Option(
        0.0, "--min-answer-rate", help="Exit non-zero if fewer answered (0-1)."
    ),
) -> None:
    """Run RAGAS (+ judge) eval and write a markdown report."""
    summary = asyncio.run(_run(max_questions, tickers or None, judge, concurrency))
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    report_path = output_dir / f"eval_{stamp}.md"
    report_path.write_text(build_report(summary, stamp))
    print(f"\nReport written to: {report_path}")
    print(f"Raw results: {summary.get('output_path')}")

    total = summary["total"] or 1
    if summary["answered"] / total < min_answer_rate:
        raise SystemExit(1)


async def _run(
    max_questions: int | None, tickers: list[str] | None, judge: bool, concurrency: int
) -> dict[str, Any]:
    from finsight.config import get_settings
    from finsight.eval.ragas_runner import run_eval

    return await run_eval(
        get_settings(),
        max_questions=max_questions,
        concurrency=concurrency,
        tickers=tickers,
        with_judge=judge,
    )


def _fmt(value: Any) -> str:
    return f"{value:.3f}" if isinstance(value, int | float) else "N/A"


def build_report(summary: dict[str, Any], stamp: str) -> str:
    lines = [
        f"# Eval Report — {stamp}",
        "",
        f"Questions: {summary['total']} · answered: {summary['answered']}"
        + ("" if summary.get("ragas_enabled", True) else " · RAGAS disabled (no judge LLM key)"),
        "",
        "## RAGAS Metrics (answered questions)",
        "",
        "| Metric | Score |",
        "|---|---|",
        f"| Faithfulness | {_fmt(summary.get('avg_faithfulness'))} |",
        f"| Answer Relevancy | {_fmt(summary.get('avg_answer_relevancy'))} |",
    ]
    if "avg_judge_composite" in summary:
        lines += [
            "",
            "## LLM Judge (1-5 scale; composite 0-1)",
            "",
            "| Metric | Score |",
            "|---|---|",
            f"| Accuracy | {_fmt(summary.get('avg_judge_accuracy'))} |",
            f"| Completeness | {_fmt(summary.get('avg_judge_completeness'))} |",
            f"| Citations | {_fmt(summary.get('avg_judge_citations'))} |",
            f"| Composite | {_fmt(summary.get('avg_judge_composite'))} |",
        ]
    lines += [
        "",
        "## Per-question",
        "",
        "| id | latency (s) | faithfulness | relevancy | answered |",
        "|---|---|---|---|---|",
    ]
    for r in summary.get("results", []):
        lines.append(
            f"| {r['id']} | {r['latency_seconds']} | {_fmt(r.get('faithfulness'))} | "
            f"{_fmt(r.get('answer_relevancy'))} | {'yes' if r.get('answer') else 'no'} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    app()
