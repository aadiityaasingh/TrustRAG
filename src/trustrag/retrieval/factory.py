from __future__ import annotations

from pathlib import Path
from typing import Protocol

from trustrag.config import EmbeddingConfig, RetrievalConfig
from trustrag.embeddings.providers import create_embedder
from trustrag.models import Chunk, RetrievedChunk
from trustrag.retrieval.bm25 import BM25Retriever
from trustrag.retrieval.dense import DenseRetriever
from trustrag.retrieval.hybrid import HybridRetriever


class BaseRetriever(Protocol):
    name: str

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]: ...


def create_retriever(
    chunks: list[Chunk],
    retrieval_cfg: RetrievalConfig,
    embedding_cfg: EmbeddingConfig,
    cache_dir: Path | None = None,
) -> BaseRetriever:
    if retrieval_cfg.strategy == "bm25":
        return BM25Retriever(chunks)

    embedder = create_embedder(embedding_cfg, cache_dir=cache_dir)
    dense = DenseRetriever(chunks, embedder)

    if retrieval_cfg.strategy == "dense":
        return dense

    if retrieval_cfg.strategy == "hybrid":
        bm25 = BM25Retriever(chunks)
        return HybridRetriever(
            bm25=bm25,
            dense=dense,
            fusion=retrieval_cfg.hybrid_fusion,
            dense_weight=retrieval_cfg.dense_weight,
            rrf_k=retrieval_cfg.rrf_k,
        )

    raise ValueError(f"Unsupported retrieval strategy: {retrieval_cfg.strategy}")
