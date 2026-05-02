from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from .models import DocumentChunk

TOKEN_RE = re.compile(r"[a-zA-Z0-9_À-ÿ]+")


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text)]


def load_chunks(index_dir: Path) -> list[DocumentChunk]:
    if not index_dir.exists() or not index_dir.is_dir():
        raise FileNotFoundError(f"Index directory not found: {index_dir}")

    chunks: list[DocumentChunk] = []
    for path in sorted(index_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".txt", ".md"}:
            continue
        raw = path.read_text(encoding="utf-8")
        parts = [part.strip() for part in re.split(r"\n\s*\n", raw) if part.strip()]
        for chunk_id, part in enumerate(parts or [raw.strip()]):
            if part:
                chunks.append(DocumentChunk(path.name, path, part, chunk_id))

    if not chunks:
        raise ValueError(f"No .txt or .md documents found in {index_dir}")
    return chunks


class LexicalRetriever:
    def __init__(self, chunks: list[DocumentChunk]):
        self.chunks = chunks
        self._chunk_terms = [Counter(tokenize(chunk.text)) for chunk in chunks]
        document_count = len(chunks)
        term_document_frequency: Counter[str] = Counter()
        for terms in self._chunk_terms:
            term_document_frequency.update(terms.keys())
        self._idf = {
            term: math.log((1 + document_count) / (1 + frequency)) + 1
            for term, frequency in term_document_frequency.items()
        }

    def search(self, query: str, top_k: int = 10) -> list[tuple[DocumentChunk, float]]:
        query_terms = Counter(tokenize(query))
        if not query_terms:
            return []

        ranked: list[tuple[DocumentChunk, float]] = []
        query_norm = self._weighted_norm(query_terms)
        for chunk, terms in zip(self.chunks, self._chunk_terms):
            dot = 0.0
            for term, q_count in query_terms.items():
                dot += q_count * terms.get(term, 0) * self._idf.get(term, 1.0) ** 2
            denom = query_norm * self._weighted_norm(terms)
            score = dot / denom if denom else 0.0
            if score > 0:
                ranked.append((chunk, score))
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[:top_k]

    def _weighted_norm(self, terms: Counter[str]) -> float:
        total = sum((count * self._idf.get(term, 1.0)) ** 2 for term, count in terms.items())
        return math.sqrt(total)
