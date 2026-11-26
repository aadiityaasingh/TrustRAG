from __future__ import annotations

import numpy as np

from trustrag.embeddings.providers import BaseEmbedder
from trustrag.models import Chunk, RetrievedChunk


class DenseRetriever:
    """Dense vector retriever using cosine similarity over normalized embeddings."""

    def __init__(self, chunks: list[Chunk], embedder: BaseEmbedder) -> None:
        self.chunks = chunks
        self.embedder = embedder
        self.name = f"dense:{embedder.name}"
        if chunks:
            texts = [c.text for c in chunks]
            self.embedder.fit(texts)
            self._matrix = self.embedder.embed_passages(texts)
        else:
            self._matrix = np.zeros((0, 1), dtype=np.float32)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if not self.chunks:
            return []
        q_vec = self.embedder.embed_query(query)
        scores = self._matrix @ q_vec
        ranked_indices = np.argsort(-scores)[:top_k]
        return [
            RetrievedChunk(
                chunk=self.chunks[int(idx)],
                score=float(scores[int(idx)]),
                rank=rank + 1,
                retriever=self.name,
            )
            for rank, idx in enumerate(ranked_indices)
        ]
