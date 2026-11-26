from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class ChunkConfig(BaseModel):
    chunk_size: int = 180
    chunk_overlap: int = 35
    unit: Literal["words", "chars"] = "words"


class EmbeddingConfig(BaseModel):
    provider: Literal["tfidf_svd", "fastembed", "openai", "gemini"] = "fastembed"
    model_name: str = "BAAI/bge-small-en-v1.5"
    dimensions: int = 256


class RetrievalConfig(BaseModel):
    strategy: Literal["bm25", "dense", "hybrid"] = "hybrid"
    top_k: int = 4
    hybrid_fusion: Literal["rrf", "weighted"] = "rrf"
    dense_weight: float = 0.6
    rrf_k: int = 60
    rerank: bool = False


class LLMConfig(BaseModel):
    provider: Literal["auto", "gemini", "openai", "local_extractive"] = "auto"
    model_name: str = "gemini-2.5-flash"
    judge_provider: Literal["auto", "gemini", "openai", "local_nli"] = "auto"
    judge_model_name: str = "gemini-2.5-flash"
    temperature: float = 0.0
    max_tokens: int = 450


class PipelineSpec(BaseModel):
    name: str
    experiment_type: str
    label: str
    chunking: ChunkConfig = Field(default_factory=ChunkConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)


class SuiteConfig(BaseModel):
    dataset_dir: str = "data"
    results_dir: str = "results"
    cache_dir: str = "cache"
    llm: LLMConfig = Field(default_factory=LLMConfig)
    base_chunking: ChunkConfig = Field(default_factory=ChunkConfig)
    base_embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    base_retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    embedding_candidates: list[EmbeddingConfig] = Field(
        default_factory=lambda: [
            EmbeddingConfig(provider="fastembed", model_name="BAAI/bge-small-en-v1.5"),
            EmbeddingConfig(provider="fastembed", model_name="sentence-transformers/all-MiniLM-L6-v2"),
            EmbeddingConfig(provider="fastembed", model_name="intfloat/e5-small-v2"),
            EmbeddingConfig(provider="tfidf_svd", model_name="tfidf-svd-256", dimensions=256),
        ]
    )
    chunk_candidates: list[ChunkConfig] = Field(
        default_factory=lambda: [
            ChunkConfig(chunk_size=90, chunk_overlap=15, unit="words"),
            ChunkConfig(chunk_size=180, chunk_overlap=35, unit="words"),
            ChunkConfig(chunk_size=320, chunk_overlap=60, unit="words"),
        ]
    )
    top_k_candidates: list[int] = Field(default_factory=lambda: [1, 3, 5, 8])

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SuiteConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)
