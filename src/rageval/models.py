from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class DocumentChunk:
    doc_id: str
    path: Path
    text: str
    chunk_id: int


@dataclass(frozen=True)
class QuestionItem:
    question: str
    answer: str | None = None
    expected_sources: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class EvalRow:
    question: str
    answer: str
    top_sources: list[str]
    faithfulness: float
    relevancy: float
    reciprocal_rank: float


@dataclass(frozen=True)
class EvalSummary:
    faithfulness: float
    relevancy: float
    mrr_at_k: float
    rows: list[EvalRow]
