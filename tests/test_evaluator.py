from pathlib import Path

from typer.testing import CliRunner

from rageval.cli import app
from rageval.evaluator import evaluate
from rageval.pytest_plugin import assert_rag_quality


ROOT = Path(__file__).resolve().parents[1]


def test_evaluate_demo_questions_scores_expected_sources():
    summary = evaluate(ROOT / "examples" / "docs", ROOT / "examples" / "questions.json")

    assert summary.faithfulness >= 0.8
    assert summary.relevancy >= 0.7
    assert summary.mrr_at_k == 1.0


def test_cli_generates_report(tmp_path):
    output = tmp_path / "report.html"
    result = CliRunner().invoke(
        app,
        [
            "run",
            "--index",
            str(ROOT / "examples" / "docs"),
            "--questions",
            str(ROOT / "examples" / "questions.json"),
            "--output",
            str(output),
            "--min-mrr",
            "1.0",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Faithfulness:" in result.output
    assert output.exists()
    assert "rageval report" in output.read_text(encoding="utf-8")


def test_pytest_helper_asserts_thresholds():
    assert_rag_quality(ROOT / "examples" / "docs", ROOT / "examples" / "questions.json", min_mrr=1.0)
