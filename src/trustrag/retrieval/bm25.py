from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from trustrag.models import Chunk, RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_SPLIT_RE = re.compile(r"[-_.]")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "to", "was", "were", "which", "with",
}


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text preserving compound identifiers (e.g. ERR-492-QUORUM) plus sub-tokens."""
    lowered = text.lower()
    tokens: list[str] = []
    for match in _TOKEN_RE.findall(lowered):
        if match in _STOPWORDS:
            continue
        tokens.append(match)
        if any(sep in match for sep in ("-", "_", ".")):
            for part in _SPLIT_RE.split(match):
                if part and part not in _STOPWORDS:
                    tokens.append(part)
    return tokens


class BM25Retriever:
    """Sparse keyword retriever using BM25Okapi."""

    name = "bm25"

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._tokenized = [tokenize_for_bm25(c.text) for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized) if chunks else None

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if not self.chunks or self._bm25 is None:
            return []
        q_tokens = tokenize_for_bm25(query)
        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = sorted(range(len(self.chunks)), key=lambda i: float(scores[i]), reverse=True)[:top_k]
        return [
            RetrievedChunk(
                chunk=self.chunks[idx],
                score=float(scores[idx]),
                rank=rank + 1,
                retriever=self.name,
            )
            for rank, idx in enumerate(ranked_indices)
        ]
