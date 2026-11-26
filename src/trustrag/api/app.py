from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from trustrag.chunking import chunk_documents
from trustrag.config import ChunkConfig, EmbeddingConfig, LLMConfig, RetrievalConfig, SuiteConfig
from trustrag.dataset import ingest_custom_directory, load_dataset, save_dataset
from trustrag.evaluation import (
    ClaimDetector,
    compute_answer_relevance,
    compute_groundedness,
)
from trustrag.evaluation.answer_metrics import compute_faithfulness
from trustrag.experiments import list_saved_reports, load_latest_report, run_experiment_suite
from trustrag.generation import LLMClient, detect_abstention
from trustrag.retrieval import create_retriever

PACKAGE_DIR = Path(__file__).resolve().parent.parent
DASHBOARD_HTML = PACKAGE_DIR / "dashboard" / "index.html"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB per uploaded document
ALLOWED_UPLOAD_EXTENSIONS = {".txt", ".md", ".pdf"}


class RunExecuteRequest(BaseModel):
    config_profile: Literal["default", "offline_fast"] = "offline_fast"
    experiment_types: list[str] | None = None


class PlaygroundRequest(BaseModel):
    question: str = Field(..., min_length=3)
    strategy: Literal["bm25", "dense", "hybrid"] = "hybrid"
    hybrid_fusion: Literal["rrf", "weighted"] = "rrf"
    embedding_provider: Literal["tfidf_svd", "fastembed", "openai", "gemini"] = "tfidf_svd"
    embedding_model: str = "tfidf-svd-256"
    chunk_size: int = Field(default=160, ge=40, le=1000)
    chunk_overlap: int = Field(default=30, ge=0, le=300)
    top_k: int = Field(default=4, ge=1, le=15)
    llm_provider: Literal["auto", "gemini", "openai", "local_extractive"] = "auto"
    llm_model: str | None = None
    api_key: str | None = None


def create_app(project_root: Path | None = None, bootstrap_if_empty: bool = True) -> FastAPI:
    resolved_default = Path(os.getenv("TRUSTRAG_ROOT", str(Path.cwd())))
    root = (project_root or resolved_default).resolve()
    load_dotenv(root / ".env")

    app = FastAPI(title="TrustRAG Evaluation Framework", version="0.1.0")
    bootstrap_state = {"running": False, "error": None}
    bootstrap_lock = threading.Lock()

    def _load_suite(profile: str = "default") -> SuiteConfig:
        cfg_file = root / "configs" / f"{profile}.yaml"
        if cfg_file.exists():
            return SuiteConfig.from_yaml(cfg_file)
        return SuiteConfig()

    def _maybe_bootstrap_async() -> None:
        if not bootstrap_if_empty:
            return
        suite = _load_suite("offline_fast")
        latest_path = root / suite.results_dir / "latest.json"
        if latest_path.exists():
            return
        with bootstrap_lock:
            if bootstrap_state["running"] or latest_path.exists():
                return
            bootstrap_state["running"] = True

            def _worker() -> None:
                try:
                    run_experiment_suite(suite=suite, base_dir=root)
                except Exception as exc:
                    bootstrap_state["error"] = str(exc)
                finally:
                    bootstrap_state["running"] = False

            threading.Thread(target=_worker, daemon=True).start()

    _maybe_bootstrap_async()

    @app.get("/health")
    def health_check() -> dict:
        return {"status": "ok", "service": "trustrag"}

    @app.get("/", response_class=HTMLResponse)
    def dashboard_home() -> HTMLResponse:
        if not DASHBOARD_HTML.exists():
            return HTMLResponse("<h1>TrustRAG Dashboard HTML missing</h1>", status_code=500)
        return HTMLResponse(DASHBOARD_HTML.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def get_status() -> dict:
        suite = _load_suite("default")
        llm = LLMClient(suite.llm)
        detector = ClaimDetector(suite.llm)
        docs, qa = load_dataset(root / suite.dataset_dir)
        by_cat: dict[str, int] = {}
        for q in qa:
            by_cat[q.category.value] = by_cat.get(q.category.value, 0) + 1
        return {
            "project_root": str(root),
            "llm_provider": llm.resolved_provider,
            "judge_provider": detector.resolved_judge,
            "num_documents": len(docs),
            "num_queries": len(qa),
            "categories": by_cat,
            "bootstrapping": bootstrap_state["running"],
            "bootstrap_error": bootstrap_state["error"],
            "runs": list_saved_reports(root / suite.results_dir),
        }

    @app.get("/api/dataset")
    def get_dataset() -> dict:
        suite = _load_suite("default")
        docs, qa = load_dataset(root / suite.dataset_dir)
        return {
            "documents": [d.model_dump() for d in docs],
            "qa_items": [q.model_dump(mode="json") for q in qa],
        }

    @app.post("/api/dataset/upload")
    async def upload_document(file: UploadFile = File(...)) -> dict:
        safe_name = Path(file.filename or "uploaded.txt").name
        suffix = Path(safe_name).suffix.lower()
        if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{suffix}'. Allowed: .txt, .md, .pdf",
            )
        raw_bytes = await file.read()
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 5 MB limit.")

        suite = _load_suite("default")
        dataset_dir = root / suite.dataset_dir
        custom_dir = dataset_dir / "custom_uploads"
        custom_dir.mkdir(parents=True, exist_ok=True)
        dest = custom_dir / safe_name
        dest.write_bytes(raw_bytes)

        docs, qa = load_dataset(dataset_dir)
        ingested = ingest_custom_directory(custom_dir, domain="uploaded")
        existing_ids = {d.doc_id for d in docs}
        added = 0
        for d in ingested:
            if d.doc_id not in existing_ids:
                docs.append(d)
                existing_ids.add(d.doc_id)
                added += 1
        save_dataset(dataset_dir, docs, qa)
        return {"uploaded": safe_name, "documents_added": added, "total_documents": len(docs)}

    @app.get("/api/runs")
    def list_runs() -> dict:
        suite = _load_suite("default")
        return {"runs": list_saved_reports(root / suite.results_dir)}

    @app.get("/api/runs/latest")
    def get_latest_run() -> dict:
        suite = _load_suite("default")
        report = load_latest_report(root / suite.results_dir)
        if report is None:
            raise HTTPException(status_code=404, detail="No experiment runs found yet.")
        return report.model_dump(mode="json")

    @app.get("/api/runs/{run_id}")
    def get_run_by_id(run_id: str) -> dict:
        suite = _load_suite("default")
        safe_id = Path(run_id).name
        path = root / suite.results_dir / "runs" / f"{safe_id}.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Run '{safe_id}' not found.")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.post("/api/runs/execute")
    def execute_run(req: RunExecuteRequest) -> dict:
        suite = _load_suite(req.config_profile)
        report = run_experiment_suite(
            suite=suite,
            base_dir=root,
            experiment_types=req.experiment_types,
        )
        return report.model_dump(mode="json")

    @app.post("/api/playground/query")
    def playground_query(req: PlaygroundRequest) -> dict:
        suite = _load_suite("default")
        docs, _ = load_dataset(root / suite.dataset_dir)
        if req.chunk_overlap >= req.chunk_size:
            raise HTTPException(status_code=400, detail="chunk_overlap must be smaller than chunk_size.")

        t0 = time.perf_counter()
        chunks = chunk_documents(
            docs,
            ChunkConfig(chunk_size=req.chunk_size, chunk_overlap=req.chunk_overlap, unit="words"),
        )
        retriever = create_retriever(
            chunks=chunks,
            retrieval_cfg=RetrievalConfig(
                strategy=req.strategy,
                hybrid_fusion=req.hybrid_fusion,
                top_k=req.top_k,
            ),
            embedding_cfg=EmbeddingConfig(
                provider=req.embedding_provider,
                model_name=req.embedding_model,
            ),
            cache_dir=root / suite.cache_dir,
        )
        retrieved = retriever.retrieve(req.question, top_k=req.top_k)

        llm_cfg = LLMConfig(
            provider=req.llm_provider,
            model_name=req.llm_model or suite.llm.model_name,
            judge_provider="auto" if req.llm_provider == "auto" else (
                req.llm_provider if req.llm_provider in {"gemini", "openai"} else "local_nli"
            ),
            judge_model_name=req.llm_model or suite.llm.judge_model_name,
        )
        llm = LLMClient(llm_cfg, api_key_override=req.api_key)
        detector = ClaimDetector(llm_cfg, api_key_override=req.api_key)
        answer = llm.generate_rag_answer(req.question, retrieved)
        abstained = detect_abstention(answer)
        claims = detector.verify_answer(answer, retrieved)

        faithfulness = compute_faithfulness(claims, abstained)
        groundedness = compute_groundedness(
            answer=answer,
            answerable=True,
            abstained=abstained,
            claims=claims,
            retrieved=retrieved,
        )
        relevance = compute_answer_relevance(
            question=req.question,
            answer=answer,
            answerable=True,
            abstained=abstained,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "question": req.question,
            "answer": answer,
            "abstained": abstained,
            "llm_provider": llm.resolved_provider,
            "judge_provider": detector.resolved_judge,
            "num_chunks_indexed": len(chunks),
            "retrieved_chunks": [r.model_dump(mode="json") for r in retrieved],
            "claims": [c.model_dump(mode="json") for c in claims],
            "metrics": {
                "faithfulness": round(faithfulness, 4),
                "groundedness": round(groundedness, 4),
                "answer_relevance": round(relevance, 4),
                "latency_ms": elapsed_ms,
            },
        }

    return app


app = create_app()
