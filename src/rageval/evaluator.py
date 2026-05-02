from __future__ import annotations

import json
import re
from pathlib import Path

from .models import EvalRow, EvalSummary, QuestionItem
from .retrieval import LexicalRetriever, load_chunks, tokenize

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "for",
    "how",
    "is",
    "of",
    "the",
    "to",
    "what",
}


def load_questions(path: Path) -> list[QuestionItem]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Questions file must be a JSON array")
    items: list[QuestionItem] = []
    for raw in data:
        expected = raw.get("expected_sources") or raw.get("expected_source") or []
        if isinstance(expected, str):
            expected = [expected]
        answer = raw.get("answer") or raw.get("ground_truth")
        items.append(QuestionItem(question=raw["question"], answer=answer, expected_sources=expected))
    return items


def evaluate(index_dir: Path, questions_path: Path, top_k: int = 10) -> EvalSummary:
    retriever = LexicalRetriever(load_chunks(index_dir))
    rows: list[EvalRow] = []

    for item in load_questions(questions_path):
        results = retriever.search(item.question, top_k=top_k)
        contexts = [chunk.text for chunk, _score in results]
        answer = item.answer or synthesize_answer(item.question, contexts)
        faithfulness = token_grounding(answer, contexts)
        relevancy = answer_relevancy(item.question, answer, contexts)
        reciprocal_rank = mrr(item.expected_sources, [chunk.doc_id for chunk, _score in results])
        rows.append(
            EvalRow(
                question=item.question,
                answer=answer,
                top_sources=[chunk.doc_id for chunk, _score in results],
                faithfulness=faithfulness,
                relevancy=relevancy,
                reciprocal_rank=reciprocal_rank,
            )
        )

    return EvalSummary(
        faithfulness=_mean(row.faithfulness for row in rows),
        relevancy=_mean(row.relevancy for row in rows),
        mrr_at_k=_mean(row.reciprocal_rank for row in rows),
        rows=rows,
    )


def synthesize_answer(question: str, contexts: list[str]) -> str:
    if not contexts:
        return ""
    question_terms = set(tokenize(question))
    best_sentence = ""
    best_score = -1
    for context in contexts:
        for sentence in re.split(r"(?<=[.!?])\s+", context):
            terms = set(tokenize(sentence))
            score = len(question_terms & terms)
            if score > best_score:
                best_sentence = sentence.strip()
                best_score = score
    return best_sentence or contexts[0][:500]


def token_grounding(answer: str, contexts: list[str]) -> float:
    answer_terms = [term for term in tokenize(answer) if len(term) > 2]
    if not answer_terms:
        return 0.0
    context_terms = set(tokenize(" ".join(contexts)))
    grounded = sum(1 for term in answer_terms if term in context_terms)
    return round(grounded / len(answer_terms), 4)


def answer_relevancy(question: str, answer: str, contexts: list[str]) -> float:
    question_terms = {term for term in tokenize(question) if len(term) > 2 and term not in STOPWORDS}
    if not question_terms:
        return 0.0
    answer_terms = set(tokenize(answer))
    context_terms = set(tokenize(" ".join(contexts)))
    answer_overlap = len(question_terms & answer_terms) / len(question_terms)
    context_overlap = len(question_terms & context_terms) / len(question_terms)
    return round((0.65 * answer_overlap) + (0.35 * context_overlap), 4)


def mrr(expected_sources: list[str], ranked_sources: list[str]) -> float:
    if not expected_sources:
        return 0.0
    expected = {source.lower() for source in expected_sources}
    for index, source in enumerate(ranked_sources, start=1):
        candidates = {source.lower(), Path(source).name.lower()}
        if expected & candidates:
            return round(1 / index, 4)
    return 0.0


def _mean(values) -> float:
    values = list(values)
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)
