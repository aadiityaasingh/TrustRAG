from __future__ import annotations

import re
from collections import Counter

from trustrag.models import (
    ClaimStatus,
    ClaimVerification,
    ErrorCategory,
    PipelineMetrics,
    QueryEvaluation,
    RetrievedChunk,
)

_CITATION_TAG_RE = re.compile(r"\[([A-Za-z0-9_:\-]+)\]")
_WORD_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_NUMBER_RE = re.compile(r"(?<!\w)[+-]?\d+(?:[.,]\d+)?%?")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "can", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "in", "into", "is", "it", "its", "of", "on",
    "or", "that", "the", "their", "this", "to", "under", "was", "were", "what", "when",
    "where", "which", "who", "why", "with", "within", "without", "would",
}


def _tokens(text: str) -> list[str]:
    cleaned = _CITATION_TAG_RE.sub("", text or "")
    return [t for t in _WORD_RE.findall(cleaned.lower()) if t not in _STOPWORDS and len(t) > 1]


def compute_faithfulness(claims: list[ClaimVerification], abstained: bool) -> float:
    if abstained and not claims:
        return 1.0
    if not claims:
        return 0.0
    supported = sum(1 for c in claims if c.status == ClaimStatus.SUPPORTED)
    return supported / len(claims)


def compute_groundedness(
    answer: str,
    answerable: bool,
    abstained: bool,
    claims: list[ClaimVerification],
    retrieved: list[RetrievedChunk],
) -> float:
    """Measure holistic grounding: claim support, valid citations, and proper abstention."""
    if not answerable:
        if abstained:
            return 1.0
        # Penalize fabricating claims on missing-info questions
        if not claims:
            return 0.0
        supported = sum(1 for c in claims if c.status == ClaimStatus.SUPPORTED)
        return round(0.25 * (supported / len(claims)), 4)

    if abstained:
        # Abstained on answerable question: safe from hallucination, partial grounding score
        return 0.4

    if not claims:
        return 0.0

    claim_score = 0.0
    for c in claims:
        if c.status == ClaimStatus.SUPPORTED:
            claim_score += 1.0
        elif c.status == ClaimStatus.UNSUPPORTED:
            claim_score += 0.0
        else:
            claim_score -= 0.5
    claim_score = max(0.0, claim_score / len(claims))

    cited_ids = set(_CITATION_TAG_RE.findall(answer or ""))
    retrieved_ids = {r.chunk.chunk_id for r in retrieved}
    if cited_ids:
        valid_cites = len(cited_ids & retrieved_ids) / len(cited_ids)
        return round(0.85 * claim_score + 0.15 * valid_cites, 4)
    return round(0.85 * claim_score, 4)


def compute_answer_relevance(
    question: str,
    answer: str,
    answerable: bool,
    abstained: bool,
) -> float:
    """Measure whether the response directly addresses the user's question."""
    if not answerable:
        return 1.0 if abstained else 0.15
    if abstained:
        return 0.0

    q_toks = set(_tokens(question))
    a_toks = set(_tokens(answer))
    if not q_toks or not a_toks:
        return 0.0

    q_cov = len(q_toks & a_toks) / len(q_toks)
    # Length sanity factor: encourage concise answers rather than empty fragments
    len_factor = min(1.0, len(a_toks) / 8.0)
    return round(min(1.0, 0.75 * q_cov + 0.25 * len_factor), 4)


def compute_factual_accuracy(
    gold_answer: str,
    generated_answer: str,
    answerable: bool,
    abstained: bool,
) -> float:
    """Compute factual agreement against gold answer (token F1 + key numeric match)."""
    if not answerable:
        return 1.0 if abstained else 0.0
    if abstained:
        return 0.0

    g_toks = _tokens(gold_answer)
    p_toks = _tokens(generated_answer)
    if not g_toks or not p_toks:
        return 0.0

    g_counts = Counter(g_toks)
    p_counts = Counter(p_toks)
    overlap = sum((g_counts & p_counts).values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(p_toks)
    recall = overlap / len(g_toks)
    f1 = (2 * precision * recall) / (precision + recall)

    g_nums = {m.replace(",", "") for m in _NUMBER_RE.findall(gold_answer)}
    p_nums = {m.replace(",", "") for m in _NUMBER_RE.findall(generated_answer)}
    if g_nums:
        num_recall = len(g_nums & p_nums) / len(g_nums)
        return round(min(1.0, 0.55 * f1 + 0.45 * num_recall), 4)
    return round(min(1.0, f1), 4)


def classify_error(
    answerable: bool,
    abstained: bool,
    recall_at_k: float,
    precision_at_k: float,
    faithfulness: float,
    answer_relevance: float,
    factual_accuracy: float,
) -> ErrorCategory:
    if not answerable:
        return ErrorCategory.GROUNDED_ACCURATE if abstained else ErrorCategory.MISSING_INFO_FAILURE

    if abstained:
        return ErrorCategory.RETRIEVAL_MISS if recall_at_k < 0.5 else ErrorCategory.FALSE_REFUSAL

    if recall_at_k == 0.0:
        return ErrorCategory.RETRIEVAL_MISS

    if faithfulness < 0.75:
        return ErrorCategory.GENERATOR_HALLUCINATION

    if factual_accuracy < 0.45 and precision_at_k < 0.45:
        return ErrorCategory.CONTEXT_POLLUTION

    if answer_relevance < 0.40:
        return ErrorCategory.LOW_RELEVANCE

    if factual_accuracy < 0.40:
        return ErrorCategory.CONTEXT_POLLUTION

    return ErrorCategory.GROUNDED_ACCURATE


def aggregate_pipeline_metrics(results: list[QueryEvaluation]) -> PipelineMetrics:
    if not results:
        return PipelineMetrics(
            recall_at_k=0.0,
            precision_at_k=0.0,
            mrr=0.0,
            hit_rate_at_k=0.0,
            faithfulness=0.0,
            groundedness=0.0,
            answer_relevance=0.0,
            factual_accuracy=0.0,
            abstention_accuracy=0.0,
            hallucination_rate_missing_info=0.0,
            false_refusal_rate=0.0,
            unsupported_claim_rate=0.0,
            avg_latency_ms=0.0,
            error_breakdown={},
            num_queries=0,
            num_answerable=0,
            num_unanswerable=0,
        )

    ans = [r for r in results if r.answerable]
    unans = [r for r in results if not r.answerable]

    def _avg(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    total_claims = sum(len(r.claims) for r in results)
    unsupported_or_contra = sum(
        1 for r in results for c in r.claims if c.status != ClaimStatus.SUPPORTED
    )
    unsupported_claim_rate = round(unsupported_or_contra / total_claims, 4) if total_claims else 0.0

    abstention_acc = _avg([1.0 if r.abstained else 0.0 for r in unans]) if unans else 1.0
    halluc_missing = round(1.0 - abstention_acc, 4) if unans else 0.0
    false_refusal = _avg([1.0 if r.abstained else 0.0 for r in ans]) if ans else 0.0

    breakdown: dict[str, int] = {}
    for r in results:
        key = r.error_category.value
        breakdown[key] = breakdown.get(key, 0) + 1

    return PipelineMetrics(
        recall_at_k=_avg([r.recall_at_k for r in ans]),
        precision_at_k=_avg([r.precision_at_k for r in ans]),
        mrr=_avg([r.mrr for r in ans]),
        hit_rate_at_k=_avg([r.hit_at_k for r in ans]),
        faithfulness=_avg([r.faithfulness for r in results]),
        groundedness=_avg([r.groundedness for r in results]),
        answer_relevance=_avg([r.answer_relevance for r in results]),
        factual_accuracy=_avg([r.factual_accuracy for r in results]),
        abstention_accuracy=abstention_acc,
        hallucination_rate_missing_info=halluc_missing,
        false_refusal_rate=false_refusal,
        unsupported_claim_rate=unsupported_claim_rate,
        avg_latency_ms=round(_avg([r.latency_ms for r in results]), 2),
        error_breakdown=breakdown,
        num_queries=len(results),
        num_answerable=len(ans),
        num_unanswerable=len(unans),
    )
