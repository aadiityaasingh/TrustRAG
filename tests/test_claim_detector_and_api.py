from pathlib import Path

from fastapi.testclient import TestClient

from trustrag.api.app import create_app
from trustrag.config import LLMConfig, SuiteConfig
from trustrag.evaluation import ClaimDetector, compute_answer_relevance, compute_groundedness
from trustrag.evaluation.answer_metrics import compute_faithfulness
from trustrag.experiments import run_experiment_suite
from trustrag.models import Chunk, ClaimStatus, RetrievedChunk


def _sample_retrieved() -> list[RetrievedChunk]:
    chunk = Chunk(
        chunk_id="doc_cloud_01::c0",
        doc_id="doc_cloud_01",
        doc_title="AetherDB v4.2",
        chunk_index=0,
        text=(
            "AetherDB v4.2 broadcasts heartbeats every 75 milliseconds. "
            "Automatic step-down occurs within 600 milliseconds if the leader fails to receive LeaseAck responses."
        ),
        start_char=0,
        end_char=180,
        word_count=28,
    )
    return [RetrievedChunk(chunk=chunk, score=0.95, rank=1, retriever="hybrid")]


def test_claim_detector_flags_supported_contradicted_and_unsupported():
    detector = ClaimDetector(LLMConfig(provider="local_extractive", judge_provider="local_nli"))
    retrieved = _sample_retrieved()

    answer = (
        "AetherDB v4.2 broadcasts heartbeats every 75 milliseconds [doc_cloud_01::c0]. "
        "AetherDB v4.2 broadcasts heartbeats every 200 milliseconds. "
        "It also exports telemetry directly to Prometheus over UDP port 9999."
    )
    claims = detector.verify_answer(answer, retrieved)
    assert len(claims) == 3
    assert claims[0].status == ClaimStatus.SUPPORTED
    assert claims[1].status == ClaimStatus.CONTRADICTED
    assert claims[2].status == ClaimStatus.UNSUPPORTED

    faith = compute_faithfulness(claims, abstained=False)
    assert abs(faith - (1.0 / 3.0)) < 1e-6


def test_abstention_metrics_on_unanswerable_query():
    ans = "I cannot answer this based on the provided context because the required information is missing."
    detector = ClaimDetector(LLMConfig(provider="local_extractive", judge_provider="local_nli"))
    claims = detector.verify_answer(ans, _sample_retrieved())
    assert claims == []
    assert compute_faithfulness(claims, abstained=True) == 1.0
    assert compute_groundedness(ans, answerable=False, abstained=True, claims=claims, retrieved=_sample_retrieved()) == 1.0
    assert compute_answer_relevance("What is the launch mass?", ans, answerable=False, abstained=True) == 1.0


def test_end_to_end_suite_and_fastapi_endpoints(tmp_path: Path):
    cfg = SuiteConfig(
        dataset_dir="data",
        results_dir="results",
        cache_dir="cache",
        llm=LLMConfig(provider="local_extractive", judge_provider="local_nli"),
    )
    cfg.base_embedding.provider = "tfidf_svd"
    cfg.base_embedding.model_name = "tfidf-svd-128"
    cfg.embedding_candidates = [cfg.base_embedding]
    cfg.chunk_candidates = [cfg.base_chunking]
    cfg.top_k_candidates = [2, 4]

    report = run_experiment_suite(cfg, base_dir=tmp_path, experiment_types=["retrieval", "robustness"])
    assert len(report.experiments) >= 5
    assert (tmp_path / "results" / "latest.json").exists()

    app = create_app(project_root=tmp_path, bootstrap_if_empty=False)
    client = TestClient(app)

    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/").status_code == 200
    status = client.get("/api/status").json()
    assert status["num_documents"] >= 16
    assert len(status["runs"]) == 1

    bad_upload = client.post(
        "/api/dataset/upload",
        files={"file": ("malware.exe", b"binary", "application/octet-stream")},
    )
    assert bad_upload.status_code == 400

    latest = client.get("/api/runs/latest").json()
    assert latest["run_id"] == report.run_id

    pg = client.post(
        "/api/playground/query",
        json={
            "question": "What telemetry fault code does AetherDB v4.2 emit?",
            "strategy": "hybrid",
            "embedding_provider": "tfidf_svd",
            "embedding_model": "tfidf-svd-128",
            "chunk_size": 160,
            "chunk_overlap": 30,
            "top_k": 4,
        },
    )
    assert pg.status_code == 200
    pg_data = pg.json()
    assert "ERR-492-QUORUM" in pg_data["answer"]
    assert pg_data["metrics"]["faithfulness"] == 1.0
