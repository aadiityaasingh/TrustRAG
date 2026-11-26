from __future__ import annotations

from typing import Literal

from trustrag.models import Chunk, RetrievedChunk
from trustrag.retrieval.bm25 import BM25Retriever
from trustrag.retrieval.dense import DenseRetriever


def _min_max_normalize(items: list[RetrievedChunk]) -> dict[str, float]:
    if not items:
        return {}
    scores = [item.score for item in items]
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-12:
        return {item.chunk.chunk_id: 1.0 if hi > 0 else 0.0 for item in items}
    return {item.chunk.chunk_id: (item.score - lo) / (hi - lo) for item in items}


class HybridRetriever:
    """Combines BM25 sparse retrieval and Dense vector retrieval via RRF or weighted fusion."""

    def __init__(
        self,
        bm25: BM25Retriever,
        dense: DenseRetriever,
        fusion: Literal["rrf", "weighted"] = "rrf",
        dense_weight: float = 0.6,
        rrf_k: int = 60,
    ) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.fusion = fusion
        self.dense_weight = dense_weight
        self.rrf_k = rrf_k
        self.chunks = bm25.chunks
        self.name = f"hybrid({fusion}):{dense.embedder.name}"

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if not self.chunks:
            return []
        pool_k = min(len(self.chunks), max(top_k * 4, 20))
        bm25_hits = self.bm25.retrieve(query, top_k=pool_k)
        dense_hits = self.dense.retrieve(query, top_k=pool_k)

        chunk_lookup: dict[str, Chunk] = {}
        for h in bm25_hits:
            chunk_lookup[h.chunk.chunk_id] = h.chunk
        for h in dense_hits:
            chunk_lookup[h.chunk.chunk_id] = h.chunk

        combined_scores: dict[str, float] = {cid: 0.0 for cid in chunk_lookup}

        if self.fusion == "rrf":
            sparse_weight = 1.0 - self.dense_weight
            for h in bm25_hits:
                combined_scores[h.chunk.chunk_id] += sparse_weight * (1.0 / (self.rrf_k + h.rank))
            for h in dense_hits:
                combined_scores[h.chunk.chunk_id] += self.dense_weight * (1.0 / (self.rrf_k + h.rank))
        else:
            bm25_norm = _min_max_normalize(bm25_hits)
            dense_norm = _min_max_normalize(dense_hits)
            sparse_weight = 1.0 - self.dense_weight
            for cid in chunk_lookup:
                combined_scores[cid] = (
                    sparse_weight * bm25_norm.get(cid, 0.0) + self.dense_weight * dense_norm.get(cid, 0.0)
                )

        ranked_ids = sorted(combined_scores, key=lambda cid: combined_scores[cid], reverse=True)[:top_k]
        return [
            RetrievedChunk(
                chunk=chunk_lookup[cid],
                score=float(combined_scores[cid]),
                rank=rank + 1,
                retriever=self.name,
            )
            for rank, cid in enumerate(ranked_ids)
        ]
