from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class QueryCategory(str, Enum):
    LEXICAL_EXACT = "lexical_exact"
    SEMANTIC_PARAPHRASE = "semantic_paraphrase"
    MULTI_HOP = "multi_hop"
    DISTRACTOR_TRAP = "distractor_trap"
    MISSING_INFO = "missing_info"


class ClaimStatus(str, Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"


class ErrorCategory(str, Enum):
    GROUNDED_ACCURATE = "grounded_accurate"
    RETRIEVAL_MISS = "retrieval_miss"
    CONTEXT_POLLUTION = "context_pollution"
    GENERATOR_HALLUCINATION = "generator_hallucination"
    MISSING_INFO_FAILURE = "missing_info_failure"
    FALSE_REFUSAL = "false_refusal"
    LOW_RELEVANCE = "low_relevance"


class Document(BaseModel):
    doc_id: str
    title: str
    domain: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    chunk_index: int
    text: str
    start_char: int
    end_char: int
    word_count: int


class GoldEvidence(BaseModel):
    doc_id: str
    quote: str


class QAItem(BaseModel):
    query_id: str
    question: str
    gold_answer: str
    answerable: bool = True
    category: QueryCategory
    evidences: list[GoldEvidence] = Field(default_factory=list)
    notes: str = ""


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    rank: int
    retriever: str
    is_relevant: bool = False


class ClaimVerification(BaseModel):
    claim: str
    status: ClaimStatus
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_chunk_id: str | None = None
    evidence_snippet: str | None = None
    reason: str = ""


class QueryEvaluation(BaseModel):
    query_id: str
    question: str
    category: QueryCategory
    answerable: bool
    gold_answer: str
    generated_answer: str
    abstained: bool
    retrieved_chunks: list[RetrievedChunk]
    claims: list[ClaimVerification]
    recall_at_k: float
    precision_at_k: float
    mrr: float
    hit_at_k: float
    faithfulness: float
    groundedness: float
    answer_relevance: float
    factual_accuracy: float
    error_category: ErrorCategory
    latency_ms: float


class PipelineMetrics(BaseModel):
    recall_at_k: float
    precision_at_k: float
    mrr: float
    hit_rate_at_k: float
    faithfulness: float
    groundedness: float
    answer_relevance: float
    factual_accuracy: float
    abstention_accuracy: float
    hallucination_rate_missing_info: float
    false_refusal_rate: float
    unsupported_claim_rate: float
    avg_latency_ms: float
    error_breakdown: dict[str, int]
    num_queries: int
    num_answerable: int
    num_unanswerable: int


class ExperimentResult(BaseModel):
    experiment_name: str
    experiment_type: str
    label: str
    config: dict[str, Any]
    metrics: PipelineMetrics
    per_query: list[QueryEvaluation]


class ExperimentSuiteReport(BaseModel):
    run_id: str
    created_at: str
    dataset_name: str
    llm_backend: str
    judge_backend: str
    experiments: list[ExperimentResult]
