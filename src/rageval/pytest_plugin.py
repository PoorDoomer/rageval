from __future__ import annotations

from pathlib import Path

from .evaluator import evaluate


def assert_rag_quality(
    index: str | Path,
    questions: str | Path,
    *,
    min_faithfulness: float = 0.7,
    min_relevancy: float = 0.7,
    min_mrr: float = 0.5,
) -> None:
    summary = evaluate(Path(index), Path(questions))
    assert summary.faithfulness >= min_faithfulness
    assert summary.relevancy >= min_relevancy
    assert summary.mrr_at_k >= min_mrr
