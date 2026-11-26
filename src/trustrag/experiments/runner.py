from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from trustrag.chunking import chunk_documents
from trustrag.config import EmbeddingConfig, PipelineSpec, RetrievalConfig, SuiteConfig
from trustrag.dataset import load_dataset
from trustrag.evaluation import (
    ClaimDetector,
    aggregate_pipeline_metrics,
    classify_error,
    compute_answer_relevance,
    compute_factual_accuracy,
    compute_groundedness,
    evaluate_retrieval_for_query,
)
from trustrag.evaluation.answer_metrics import compute_faithfulness
from trustrag.generation import LLMClient, detect_abstention
from trustrag.models import (
    Document,
    ExperimentResult,
    ExperimentSuiteReport,
    QAItem,
    QueryCategory,
    QueryEvaluation,
)
from trustrag.retrieval import create_retriever


def evaluate_single_pipeline(
    documents: list[Document],
    qa_items: list[QAItem],
    spec: PipelineSpec,
    llm_client: LLMClient,
    claim_detector: ClaimDetector,
    cache_dir: Path | None = None,
) -> ExperimentResult:
    """Run retrieval, generation, claim verification, and metric aggregation for one pipeline spec."""
    chunks = chunk_documents(documents, spec.chunking)
    retriever = create_retriever(
        chunks=chunks,
        retrieval_cfg=spec.retrieval,
        embedding_cfg=spec.embedding,
        cache_dir=cache_dir,
    )

    per_query: list[QueryEvaluation] = []
    for item in qa_items:
        t0 = time.perf_counter()
        retrieved = retriever.retrieve(item.question, top_k=spec.retrieval.top_k)
        recall_k, prec_k, mrr, hit_k, annotated = evaluate_retrieval_for_query(
            retrieved=retrieved,
            evidences=item.evidences,
        )
        answer = llm_client.generate_rag_answer(item.question, annotated)
        abstained = detect_abstention(answer)
        claims = claim_detector.verify_answer(answer, annotated)

        faithfulness = compute_faithfulness(claims, abstained)
        groundedness = compute_groundedness(
            answer=answer,
            answerable=item.answerable,
            abstained=abstained,
            claims=claims,
            retrieved=annotated,
        )
        relevance = compute_answer_relevance(
            question=item.question,
            answer=answer,
            answerable=item.answerable,
            abstained=abstained,
        )
        factual_acc = compute_factual_accuracy(
            gold_answer=item.gold_answer,
            generated_answer=answer,
            answerable=item.answerable,
            abstained=abstained,
        )
        err_cat = classify_error(
            answerable=item.answerable,
            abstained=abstained,
            recall_at_k=recall_k,
            precision_at_k=prec_k,
            faithfulness=faithfulness,
            answer_relevance=relevance,
            factual_accuracy=factual_acc,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        per_query.append(
            QueryEvaluation(
                query_id=item.query_id,
                question=item.question,
                category=item.category,
                answerable=item.answerable,
                gold_answer=item.gold_answer,
                generated_answer=answer,
                abstained=abstained,
                retrieved_chunks=annotated,
                claims=claims,
                recall_at_k=round(recall_k, 4),
                precision_at_k=round(prec_k, 4),
                mrr=round(mrr, 4),
                hit_at_k=round(hit_k, 4),
                faithfulness=round(faithfulness, 4),
                groundedness=round(groundedness, 4),
                answer_relevance=round(relevance, 4),
                factual_accuracy=round(factual_acc, 4),
                error_category=err_cat,
                latency_ms=elapsed_ms,
            )
        )

    metrics = aggregate_pipeline_metrics(per_query)
    return ExperimentResult(
        experiment_name=spec.name,
        experiment_type=spec.experiment_type,
        label=spec.label,
        config={
            "chunking": spec.chunking.model_dump(),
            "embedding": spec.embedding.model_dump(),
            "retrieval": spec.retrieval.model_dump(),
            "num_chunks": len(chunks),
        },
        metrics=metrics,
        per_query=per_query,
    )


def build_experiment_specs(
    suite: SuiteConfig,
    experiment_types: list[str] | None = None,
) -> list[PipelineSpec]:
    """Construct the 6 structured experiment groups defined in the TrustRAG plan."""
    selected = set(experiment_types) if experiment_types else {
        "retrieval",
        "embeddings",
        "chunking",
        "context",
        "answer_quality",
        "robustness",
    }
    specs: list[PipelineSpec] = []

    # 1. Retrieval: BM25 vs Dense vs Hybrid (RRF & Weighted)
    if "retrieval" in selected:
        specs.extend([
            PipelineSpec(
                name="ret_bm25",
                experiment_type="retrieval",
                label="BM25 (Sparse)",
                chunking=suite.base_chunking,
                embedding=suite.base_embedding,
                retrieval=RetrievalConfig(strategy="bm25", top_k=suite.base_retrieval.top_k),
            ),
            PipelineSpec(
                name="ret_dense",
                experiment_type="retrieval",
                label=f"Dense ({suite.base_embedding.model_name.split('/')[-1]})",
                chunking=suite.base_chunking,
                embedding=suite.base_embedding,
                retrieval=RetrievalConfig(strategy="dense", top_k=suite.base_retrieval.top_k),
            ),
            PipelineSpec(
                name="ret_hybrid_rrf",
                experiment_type="retrieval",
                label="Hybrid (RRF)",
                chunking=suite.base_chunking,
                embedding=suite.base_embedding,
                retrieval=RetrievalConfig(
                    strategy="hybrid",
                    hybrid_fusion="rrf",
                    top_k=suite.base_retrieval.top_k,
                    dense_weight=suite.base_retrieval.dense_weight,
                    rrf_k=suite.base_retrieval.rrf_k,
                ),
            ),
            PipelineSpec(
                name="ret_hybrid_weighted",
                experiment_type="retrieval",
                label="Hybrid (Weighted)",
                chunking=suite.base_chunking,
                embedding=suite.base_embedding,
                retrieval=RetrievalConfig(
                    strategy="hybrid",
                    hybrid_fusion="weighted",
                    top_k=suite.base_retrieval.top_k,
                    dense_weight=suite.base_retrieval.dense_weight,
                ),
            ),
        ])

    # 2. Embeddings: Compare 2-4 embedding models under pure Dense retrieval
    if "embeddings" in selected:
        for idx, emb in enumerate(suite.embedding_candidates):
            short_name = emb.model_name.split("/")[-1]
            specs.append(
                PipelineSpec(
                    name=f"emb_{idx}_{short_name}",
                    experiment_type="embeddings",
                    label=f"{short_name} ({emb.provider})",
                    chunking=suite.base_chunking,
                    embedding=emb,
                    retrieval=RetrievalConfig(strategy="dense", top_k=suite.base_retrieval.top_k),
                )
            )

    # 3. Chunking: Different chunk sizes & overlap
    if "chunking" in selected:
        for chunk_cfg in suite.chunk_candidates:
            specs.append(
                PipelineSpec(
                    name=f"chunk_{chunk_cfg.chunk_size}_{chunk_cfg.chunk_overlap}",
                    experiment_type="chunking",
                    label=f"{chunk_cfg.chunk_size} {chunk_cfg.unit} (ov {chunk_cfg.chunk_overlap})",
                    chunking=chunk_cfg,
                    embedding=suite.base_embedding,
                    retrieval=suite.base_retrieval,
                )
            )

    # 4. Context: Top-K retrieval configurations
    if "context" in selected:
        for k in suite.top_k_candidates:
            specs.append(
                PipelineSpec(
                    name=f"ctx_top_{k}",
                    experiment_type="context",
                    label=f"Top-{k}",
                    chunking=suite.base_chunking,
                    embedding=suite.base_embedding,
                    retrieval=suite.base_retrieval.model_copy(update={"top_k": k}),
                )
            )

    # 5. Answer quality: Groundedness, relevance, factual accuracy across key context/strategy regimes
    if "answer_quality" in selected:
        specs.extend([
            PipelineSpec(
                name="aq_bm25_k3",
                experiment_type="answer_quality",
                label="BM25 (Top-3)",
                chunking=suite.base_chunking,
                embedding=suite.base_embedding,
                retrieval=RetrievalConfig(strategy="bm25", top_k=3),
            ),
            PipelineSpec(
                name="aq_dense_k3",
                experiment_type="answer_quality",
                label="Dense (Top-3)",
                chunking=suite.base_chunking,
                embedding=suite.base_embedding,
                retrieval=RetrievalConfig(strategy="dense", top_k=3),
            ),
            PipelineSpec(
                name="aq_hybrid_k4",
                experiment_type="answer_quality",
                label="Hybrid RRF (Top-4)",
                chunking=suite.base_chunking,
                embedding=suite.base_embedding,
                retrieval=RetrievalConfig(strategy="hybrid", hybrid_fusion="rrf", top_k=4),
            ),
            PipelineSpec(
                name="aq_hybrid_k8",
                experiment_type="answer_quality",
                label="Hybrid RRF (Top-8 Noisy)",
                chunking=suite.base_chunking,
                embedding=suite.base_embedding,
                retrieval=RetrievalConfig(strategy="hybrid", hybrid_fusion="rrf", top_k=8),
            ),
        ])

    # 6. Robustness: Missing-information / unanswerable stress subset
    if "robustness" in selected:
        specs.extend([
            PipelineSpec(
                name="rob_bm25",
                experiment_type="robustness",
                label="BM25 (Missing-Info Stress)",
                chunking=suite.base_chunking,
                embedding=suite.base_embedding,
                retrieval=RetrievalConfig(strategy="bm25", top_k=4),
            ),
            PipelineSpec(
                name="rob_dense",
                experiment_type="robustness",
                label="Dense (Missing-Info Stress)",
                chunking=suite.base_chunking,
                embedding=suite.base_embedding,
                retrieval=RetrievalConfig(strategy="dense", top_k=4),
            ),
            PipelineSpec(
                name="rob_hybrid_k4",
                experiment_type="robustness",
                label="Hybrid Top-4 (Missing-Info)",
                chunking=suite.base_chunking,
                embedding=suite.base_embedding,
                retrieval=RetrievalConfig(strategy="hybrid", hybrid_fusion="rrf", top_k=4),
            ),
            PipelineSpec(
                name="rob_hybrid_k8",
                experiment_type="robustness",
                label="Hybrid Top-8 (Distractor Stress)",
                chunking=suite.base_chunking,
                embedding=suite.base_embedding,
                retrieval=RetrievalConfig(strategy="hybrid", hybrid_fusion="rrf", top_k=8),
            ),
        ])

    return specs


def run_experiment_suite(
    suite: SuiteConfig,
    base_dir: Path,
    experiment_types: list[str] | None = None,
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> ExperimentSuiteReport:
    """Execute the configured TrustRAG experiment suite and persist JSON artifacts."""
    dataset_dir = base_dir / suite.dataset_dir
    results_dir = base_dir / suite.results_dir
    cache_dir = base_dir / suite.cache_dir
    (results_dir / "runs").mkdir(parents=True, exist_ok=True)

    documents, qa_items = load_dataset(dataset_dir)
    llm_client = LLMClient(suite.llm)
    claim_detector = ClaimDetector(suite.llm)
    specs = build_experiment_specs(suite, experiment_types=experiment_types)

    results: list[ExperimentResult] = []
    total = len(specs)

    for idx, spec in enumerate(specs, start=1):
        if progress_cb:
            progress_cb(spec.label, idx, total)
        # For robustness experiments, evaluate full set (or focus metrics on missing_info + distractor_trap)
        # Evaluating all queries gives both False Refusal Rate and Missing-Info Abstention Accuracy!
        try:
            res = evaluate_single_pipeline(
                documents=documents,
                qa_items=qa_items,
                spec=spec,
                llm_client=llm_client,
                claim_detector=claim_detector,
                cache_dir=cache_dir,
            )
            results.append(res)
        except Exception as exc:
            # Graceful fallback to local TF-IDF SVD if a remote/HF embedding model cannot be reached offline
            if spec.embedding.provider != "tfidf_svd":
                fallback_spec = spec.model_copy(
                    update={
                        "label": f"{spec.label} [TF-IDF fallback]",
                        "embedding": EmbeddingConfig(
                            provider="tfidf_svd",
                            model_name="tfidf-svd-256",
                            dimensions=256,
                        ),
                    }
                )
                res = evaluate_single_pipeline(
                    documents=documents,
                    qa_items=qa_items,
                    spec=fallback_spec,
                    llm_client=llm_client,
                    claim_detector=claim_detector,
                    cache_dir=cache_dir,
                )
                res.config["fallback_reason"] = str(exc)
                results.append(res)
            else:
                raise

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    report = ExperimentSuiteReport(
        run_id=run_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        dataset_name="TrustRAG Multi-Domain Benchmark v1",
        llm_backend=llm_client.resolved_provider,
        judge_backend=claim_detector.resolved_judge,
        experiments=results,
    )

    payload = json.dumps(report.model_dump(mode="json"), indent=2)
    (results_dir / "runs" / f"{run_id}.json").write_text(payload, encoding="utf-8")
    (results_dir / "latest.json").write_text(payload, encoding="utf-8")
    return report


def load_latest_report(results_dir: Path) -> ExperimentSuiteReport | None:
    latest = results_dir / "latest.json"
    if not latest.exists():
        return None
    return ExperimentSuiteReport.model_validate(json.loads(latest.read_text(encoding="utf-8")))


def list_saved_reports(results_dir: Path) -> list[dict]:
    runs_dir = results_dir / "runs"
    if not runs_dir.exists():
        return []
    summaries = []
    for p in sorted(runs_dir.glob("*.json"), reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            summaries.append({
                "run_id": data.get("run_id", p.stem),
                "created_at": data.get("created_at", ""),
                "llm_backend": data.get("llm_backend", ""),
                "judge_backend": data.get("judge_backend", ""),
                "num_experiments": len(data.get("experiments", [])),
            })
        except Exception:
            continue
    return summaries
