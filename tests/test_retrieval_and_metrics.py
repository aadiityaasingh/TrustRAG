from trustrag.chunking import chunk_documents
from trustrag.config import ChunkConfig, EmbeddingConfig, RetrievalConfig
from trustrag.dataset import build_default_dataset
from trustrag.evaluation import evaluate_retrieval_for_query
from trustrag.models import Chunk, GoldEvidence, RetrievedChunk
from trustrag.retrieval import create_retriever


def test_bm25_finds_exact_fault_code():
    docs, qa = build_default_dataset()
    chunks = chunk_documents(docs, ChunkConfig(chunk_size=120, chunk_overlap=20))
    bm25 = create_retriever(
        chunks,
        RetrievalConfig(strategy="bm25", top_k=3),
        EmbeddingConfig(provider="tfidf_svd"),
    )
    q = next(item for item in qa if item.query_id == "q_lex_01")
    hits = bm25.retrieve(q.question, top_k=3)
    recall, prec, mrr, hit, _ = evaluate_retrieval_for_query(hits, q.evidences)
    assert hit == 1.0
    assert recall == 1.0
    assert mrr >= 0.5
    assert prec > 0.0


def test_dense_and_hybrid_retrievers_rank_relevant_chunks():
    docs, qa = build_default_dataset()
    chunks = chunk_documents(docs, ChunkConfig(chunk_size=140, chunk_overlap=25))
    emb_cfg = EmbeddingConfig(provider="tfidf_svd", model_name="tfidf-svd-128", dimensions=128)

    dense = create_retriever(chunks, RetrievalConfig(strategy="dense", top_k=4), emb_cfg)
    hybrid_rrf = create_retriever(chunks, RetrievalConfig(strategy="hybrid", hybrid_fusion="rrf", top_k=4), emb_cfg)
    hybrid_w = create_retriever(chunks, RetrievalConfig(strategy="hybrid", hybrid_fusion="weighted", top_k=4), emb_cfg)

    q = next(item for item in qa if item.query_id == "q_sem_01")
    for retriever in (dense, hybrid_rrf, hybrid_w):
        hits = retriever.retrieve(q.question, top_k=4)
        assert len(hits) == 4
        recall, _, mrr, _, _ = evaluate_retrieval_for_query(hits, q.evidences)
        assert recall == 1.0
        assert mrr > 0.0


def test_retrieval_metrics_math():
    c1 = Chunk(
        chunk_id="doc_cloud_01::c0",
        doc_id="doc_cloud_01",
        doc_title="AetherDB",
        chunk_index=0,
        text="Unrelated preamble about cluster topology and availability zones.",
        start_char=0,
        end_char=64,
        word_count=9,
    )
    c2 = Chunk(
        chunk_id="doc_cloud_01::c1",
        doc_id="doc_cloud_01",
        doc_title="AetherDB",
        chunk_index=1,
        text="AetherDB raises internal fault code ERR-492-QUORUM in the control plane telemetry stream.",
        start_char=65,
        end_char=154,
        word_count=13,
    )
    hits = [
        RetrievedChunk(chunk=c1, score=0.4, rank=1, retriever="bm25"),
        RetrievedChunk(chunk=c2, score=0.9, rank=2, retriever="bm25"),
    ]
    evidences = [
        GoldEvidence(
            doc_id="doc_cloud_01",
            quote="AetherDB raises internal fault code ERR-492-QUORUM in the control plane telemetry stream.",
        ),
        GoldEvidence(
            doc_id="doc_cloud_03",
            quote="Data Encryption Keys (DEKs) are rotated automatically every 30 days.",
        ),
    ]
    recall, prec, mrr, hit, annotated = evaluate_retrieval_for_query(hits, evidences)
    assert hit == 1.0
    assert recall == 0.5
    assert prec == 0.5
    assert mrr == 0.5
    assert annotated[0].is_relevant is False
    assert annotated[1].is_relevant is True

    r0, p0, mrr0, h0, _ = evaluate_retrieval_for_query(
        hits, [GoldEvidence(doc_id="nonexistent_doc", quote="unrelated")]
    )
    assert (r0, p0, mrr0, h0) == (0.0, 0.0, 0.0, 0.0)
