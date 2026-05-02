from __future__ import annotations

import json
from pathlib import Path

import typer

from .evaluator import evaluate
from .report import write_report

app = typer.Typer(help="Evaluate RAG retrieval and answer quality.")


@app.callback()
def main() -> None:
    """Evaluate RAG systems from the command line."""


@app.command()
def run(
    index: Path = typer.Option(..., "--index", help="Directory containing .txt/.md documents."),
    questions: Path = typer.Option(..., "--questions", help="JSON array of questions."),
    output: Path = typer.Option(Path("report.html"), "--output", "-o", help="HTML report path."),
    top_k: int = typer.Option(10, "--top-k", min=1, help="Number of retrieved contexts to score."),
    json_output: Path | None = typer.Option(None, "--json-output", help="Optional machine-readable summary."),
    min_faithfulness: float = typer.Option(0.0, "--min-faithfulness", help="Fail if below threshold."),
    min_relevancy: float = typer.Option(0.0, "--min-relevancy", help="Fail if below threshold."),
    min_mrr: float = typer.Option(0.0, "--min-mrr", help="Fail if below threshold."),
) -> None:
    summary = evaluate(index, questions, top_k=top_k)
    report_path = write_report(summary, output, top_k=top_k)

    typer.echo(
        f"Faithfulness: {summary.faithfulness:.2f} | "
        f"Relevancy: {summary.relevancy:.2f} | "
        f"MRR@{top_k}: {summary.mrr_at_k:.2f}"
    )
    typer.echo(f"HTML report generated: {report_path}")

    if json_output:
        json_output.write_text(
            json.dumps(
                {
                    "faithfulness": summary.faithfulness,
                    "relevancy": summary.relevancy,
                    "mrr_at_k": summary.mrr_at_k,
                    "rows": [row.__dict__ for row in summary.rows],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    failed = (
        summary.faithfulness < min_faithfulness
        or summary.relevancy < min_relevancy
        or summary.mrr_at_k < min_mrr
    )
    if failed:
        raise typer.Exit(code=2)
