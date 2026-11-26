from __future__ import annotations

import hashlib
import os
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from trustrag.config import EmbeddingConfig


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    if matrix.ndim == 1:
        norm = float(np.linalg.norm(matrix))
        return (matrix / norm).astype(np.float32) if norm > 1e-12 else matrix.astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (matrix / norms).astype(np.float32)


class BaseEmbedder(ABC):
    name: str

    def fit(self, passages: list[str]) -> None:
        """Optional corpus fitting hook (used by TF-IDF/SVD)."""

    @abstractmethod
    def embed_passages(self, passages: list[str]) -> np.ndarray:
        """Return (N, D) L2-normalized float32 embeddings."""

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Return (D,) L2-normalized float32 embedding."""


class TfidfSvdEmbedder(BaseEmbedder):
    """Fast, zero-network dense embedder via character+word TF-IDF and TruncatedSVD (LSA)."""

    def __init__(self, model_name: str = "tfidf-svd-256", dimensions: int = 256) -> None:
        self.name = model_name
        self.dimensions = dimensions
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=12000,
        )
        self._svd: TruncatedSVD | None = None
        self._fitted = False

    def fit(self, passages: list[str]) -> None:
        if not passages:
            return
        tfidf = self._vectorizer.fit_transform(passages)
        max_comp = min(self.dimensions, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
        if max_comp >= 2:
            self._svd = TruncatedSVD(n_components=max_comp, random_state=42)
            self._svd.fit(tfidf)
        else:
            self._svd = None
        self._fitted = True

    def embed_passages(self, passages: list[str]) -> np.ndarray:
        if not self._fitted:
            self.fit(passages)
        tfidf = self._vectorizer.transform(passages)
        if self._svd is not None:
            reduced = self._svd.transform(tfidf)
            return normalize(reduced, norm="l2").astype(np.float32)
        return normalize(tfidf, norm="l2").toarray().astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfSvdEmbedder must be fitted or embed_passages called before embed_query.")
        tfidf = self._vectorizer.transform([query])
        if self._svd is not None:
            reduced = self._svd.transform(tfidf)
            return normalize(reduced, norm="l2")[0].astype(np.float32)
        return normalize(tfidf, norm="l2").toarray()[0].astype(np.float32)


class FastEmbedder(BaseEmbedder):
    """Local ONNX-backed transformer embedder via FastEmbed with disk caching."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: Path | None = None) -> None:
        self.name = model_name
        self.cache_dir = cache_dir
        self._model = None

    def _get_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.name)
        return self._model

    def _cache_path(self, prefix: str, texts: list[str]) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha256(
            (self.name + "::" + prefix + "::" + "\n".join(texts)).encode("utf-8")
        ).hexdigest()[:24]
        out_dir = self.cache_dir / "embeddings"
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / f"{digest}.npy"

    def embed_passages(self, passages: list[str]) -> np.ndarray:
        cache_file = self._cache_path("passage", passages)
        if cache_file is not None and cache_file.exists():
            return np.load(cache_file)

        model = self._get_model()
        if hasattr(model, "passage_embed"):
            vecs = list(model.passage_embed(passages))
        else:
            vecs = list(model.embed(passages))
        arr = _l2_normalize(np.asarray(vecs, dtype=np.float32))
        if cache_file is not None:
            np.save(cache_file, arr)
        return arr

    def embed_query(self, query: str) -> np.ndarray:
        cache_file = self._cache_path("query", [query])
        if cache_file is not None and cache_file.exists():
            return np.load(cache_file)[0]

        model = self._get_model()
        if hasattr(model, "query_embed"):
            vecs = list(model.query_embed([query]))
        else:
            vecs = list(model.embed([query]))
        arr = _l2_normalize(np.asarray(vecs, dtype=np.float32))
        if cache_file is not None:
            np.save(cache_file, arr)
        return arr[0]


class OpenAIEmbedder(BaseEmbedder):
    """OpenAI or OpenAI-compatible embeddings API provider."""

    def __init__(self, model_name: str = "text-embedding-3-small", cache_dir: Path | None = None) -> None:
        self.name = model_name
        self.cache_dir = cache_dir
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is required for OpenAIEmbedder.")
            base_url = os.getenv("OPENAI_BASE_URL") or None
            self._client = OpenAI(api_key=api_key, base_url=base_url)
        return self._client

    def embed_passages(self, passages: list[str]) -> np.ndarray:
        client = self._get_client()
        vectors: list[list[float]] = []
        batch_size = 64
        for i in range(0, len(passages), batch_size):
            resp = client.embeddings.create(model=self.name, input=passages[i : i + batch_size])
            vectors.extend(item.embedding for item in resp.data)
        return _l2_normalize(np.asarray(vectors, dtype=np.float32))

    def embed_query(self, query: str) -> np.ndarray:
        client = self._get_client()
        resp = client.embeddings.create(model=self.name, input=[query])
        return _l2_normalize(np.asarray(resp.data[0].embedding, dtype=np.float32))


class GeminiEmbedder(BaseEmbedder):
    """Google Gemini Embeddings API provider."""

    def __init__(self, model_name: str = "text-embedding-004") -> None:
        self.name = model_name
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai

            api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY is required for GeminiEmbedder.")
            self._client = genai.Client(api_key=api_key)
        return self._client

    def embed_passages(self, passages: list[str]) -> np.ndarray:
        client = self._get_client()
        vectors: list[list[float]] = []
        for text in passages:
            resp = client.models.embed_content(model=self.name, contents=text)
            vectors.append(resp.embeddings[0].values)
        return _l2_normalize(np.asarray(vectors, dtype=np.float32))

    def embed_query(self, query: str) -> np.ndarray:
        client = self._get_client()
        resp = client.models.embed_content(model=self.name, contents=query)
        return _l2_normalize(np.asarray(resp.embeddings[0].values, dtype=np.float32))


def create_embedder(config: EmbeddingConfig, cache_dir: Path | None = None) -> BaseEmbedder:
    if config.provider == "tfidf_svd":
        return TfidfSvdEmbedder(model_name=config.model_name, dimensions=config.dimensions)
    if config.provider == "fastembed":
        return FastEmbedder(model_name=config.model_name, cache_dir=cache_dir)
    if config.provider == "openai":
        return OpenAIEmbedder(model_name=config.model_name, cache_dir=cache_dir)
    if config.provider == "gemini":
        return GeminiEmbedder(model_name=config.model_name)
    raise ValueError(f"Unsupported embedding provider: {config.provider}")
