from __future__ import annotations

import re

from trustrag.models import Chunk, GoldEvidence, RetrievedChunk

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def evidence_matches_chunk(chunk: Chunk, evidence: GoldEvidence, min_token_overlap: float = 0.65) -> bool:
    """Check if a chunk covers a gold evidence span (supports varying chunk sizes fairly)."""
    if chunk.doc_id != evidence.doc_id:
        return False
    norm_chunk = _norm_ws(chunk.text)
    norm_quote = _norm_ws(evidence.quote)
    if not norm_quote:
        return False
    if norm_quote in norm_chunk:
        return True

    # Handle chunk boundary splits: check contiguous prefix/suffix or strong token containment
    quote_tokens = _tokens(norm_quote)
    chunk_tokens = set(_tokens(norm_chunk))
    if not quote_tokens:
        return False
    matched = sum(1 for t in quote_tokens if t in chunk_tokens)
    return (matched / len(quote_tokens)) >= min_token_overlap


def is_chunk_relevant(chunk: Chunk, evidences: list[GoldEvidence]) -> bool:
    return any(evidence_matches_chunk(chunk, ev) for ev in evidences)


def evaluate_retrieval_for_query(
    retrieved: list[RetrievedChunk],
    evidences: list[GoldEvidence],
) -> tuple[float, float, float, float, list[RetrievedChunk]]:
    """Compute Recall@K, Precision@K, MRR, and Hit@K and annotate chunk relevance."""
    if not evidences or not retrieved:
        annotated = [
            item.model_copy(update={"is_relevant": False})
            for item in retrieved
        ]
        return 0.0, 0.0, 0.0, 0.0, annotated

    annotated: list[RetrievedChunk] = []
    relevant_count = 0
    first_relevant_rank: int | None = None
    covered_evidence_indices: set[int] = set()

    for item in retrieved:
        hit_indices = [
            idx for idx, ev in enumerate(evidences) if evidence_matches_chunk(item.chunk, ev)
        ]
        rel = len(hit_indices) > 0
        if rel:
            relevant_count += 1
            if first_relevant_rank is None:
                first_relevant_rank = item.rank
            covered_evidence_indices.update(hit_indices)
        annotated.append(item.model_copy(update={"is_relevant": rel}))

    recall_at_k = len(covered_evidence_indices) / len(evidences)
    precision_at_k = relevant_count / len(retrieved)
    mrr = (1.0 / first_relevant_rank) if first_relevant_rank is not None else 0.0
    hit_at_k = 1.0 if relevant_count > 0 else 0.0
    return recall_at_k, precision_at_k, mrr, hit_at_k, annotated
