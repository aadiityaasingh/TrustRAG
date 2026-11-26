from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

from trustrag.chunking import chunk_documents
from trustrag.config import ChunkConfig, EmbeddingConfig, RetrievalConfig, SuiteConfig
from trustrag.dataset import build_default_dataset, load_dataset, save_dataset
from trustrag.evaluation import ClaimDetector
from trustrag.experiments import run_experiment_suite
from trustrag.generation import LLMClient
from trustrag.retrieval import create_retriever


def main() -> None:
    parser = argparse.ArgumentParser(prog="trustrag", description="TrustRAG Groundedness & Hallucination Evaluation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ds = sub.add_parser("build-dataset", help="Generate and verify the default benchmark dataset")
    p_ds.add_argument("--root", default=".", help="Project root directory")

    p_run = sub.add_parser("run", help="Run the full TrustRAG experiment suite")
    p_run.add_argument("--root", default=".", help="Project root directory")
    p_run.add_argument("--config", default="configs/offline_fast.yaml", help="Path to YAML suite config")
    p_run.add_argument(
        "--experiments",
        nargs="*",
        default=None,
        help="Optional subset: retrieval embeddings chunking context answer_quality robustness",
    )

    p_serve = sub.add_parser("serve", help="Launch the TrustRAG FastAPI evaluation dashboard")
    p_serve.add_argument("--root", default=".", help="Project root directory")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    p_q = sub.add_parser("query", help="Run a single interactive TrustRAG query in the terminal")
    p_q.add_argument("question", help="Question to answer")
    p_q.add_argument("--root", default=".")
    p_q.add_argument("--strategy", default="hybrid", choices=["bm25", "dense", "hybrid"])
    p_q.add_argument("--top-k", type=int, default=4)

    args = parser.parse_args()
    root = Path(args.root).resolve()
    load_dotenv(root / ".env")

    if args.command == "build-dataset":
        docs, qa = build_default_dataset()
        save_dataset(root / "data", docs, qa)
        print(f"Saved {len(docs)} documents and {len(qa)} verified QA items to {root / 'data'}")
        return

    if args.command == "run":
        cfg_path = Path(args.config)
        if not cfg_path.is_absolute():
            cfg_path = root / cfg_path
        suite = SuiteConfig.from_yaml(cfg_path)

        def _progress(label: str, idx: int, total: int) -> None:
            print(f"[{idx}/{total}] Running experiment: {label} ...")

        report = run_experiment_suite(
            suite=suite,
            base_dir=root,
            experiment_types=args.experiments,
            progress_cb=_progress,
        )
        print(f"\nCompleted run {report.run_id} ({len(report.experiments)} experiments)")
        print(f"LLM backend: {report.llm_backend} | Judge backend: {report.judge_backend}")
        for exp in report.experiments:
            m = exp.metrics
            print(
                f"  [{exp.experiment_type:14}] {exp.label:32} | "
                f"R@K={m.recall_at_k:.2f} P@K={m.precision_at_k:.2f} MRR={m.mrr:.2f} | "
                f"Faith={m.faithfulness:.2f} Ground={m.groundedness:.2f} Rel={m.answer_relevance:.2f} Abst={m.abstention_accuracy:.2f}"
            )
        return

    if args.command == "serve":
        from trustrag.api.app import create_app

        app = create_app(project_root=root)
        uvicorn.run(app, host=args.host, port=args.port)
        return

    if args.command == "query":
        suite = SuiteConfig()
        docs, _ = load_dataset(root / suite.dataset_dir)
        chunks = chunk_documents(docs, ChunkConfig(chunk_size=160, chunk_overlap=30))
        retriever = create_retriever(
            chunks=chunks,
            retrieval_cfg=RetrievalConfig(strategy=args.strategy, top_k=args.top_k),
            embedding_cfg=EmbeddingConfig(provider="tfidf_svd", model_name="tfidf-svd-256"),
            cache_dir=root / suite.cache_dir,
        )
        retrieved = retriever.retrieve(args.question, top_k=args.top_k)
        llm = LLMClient(suite.llm)
        detector = ClaimDetector(suite.llm)
        ans = llm.generate_rag_answer(args.question, retrieved)
        claims = detector.verify_answer(ans, retrieved)
        print("\nAnswer:", ans)
        print("\nClaims:")
        for c in claims:
            print(f"  - [{c.status.value.upper()} {c.confidence:.2f}] {c.claim} ({c.reason})")


if __name__ == "__main__":
    main()
