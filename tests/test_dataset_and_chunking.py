from pathlib import Path

from trustrag.chunking import chunk_document, chunk_documents
from trustrag.config import ChunkConfig
from trustrag.dataset import (
    build_default_dataset,
    load_dataset,
    save_dataset,
    verify_dataset_integrity,
)
from trustrag.models import QueryCategory


def test_default_dataset_integrity():
    docs, qa = build_default_dataset()
    assert len(docs) >= 16
    assert len(qa) >= 40
    errors = verify_dataset_integrity(docs, qa)
    assert errors == []

    categories = {q.category for q in qa}
    assert categories == {
        QueryCategory.LEXICAL_EXACT,
        QueryCategory.SEMANTIC_PARAPHRASE,
        QueryCategory.MULTI_HOP,
        QueryCategory.DISTRACTOR_TRAP,
        QueryCategory.MISSING_INFO,
    }


def test_save_and_load_dataset(tmp_path: Path):
    docs, qa = build_default_dataset()
    save_dataset(tmp_path, docs, qa)
    loaded_docs, loaded_qa = load_dataset(tmp_path)
    assert len(loaded_docs) == len(docs)
    assert len(loaded_qa) == len(qa)


def test_chunking_preserves_offsets_and_overlap():
    docs, _ = build_default_dataset()
    doc = docs[0]
    cfg = ChunkConfig(chunk_size=70, chunk_overlap=15, unit="words")
    chunks = chunk_document(doc, cfg)
    assert len(chunks) >= 3
    for idx, ch in enumerate(chunks):
        assert ch.chunk_index == idx
        assert doc.text[ch.start_char:ch.end_char] == ch.text
        assert ch.word_count <= 70

    all_chunks = chunk_documents(docs, ChunkConfig(chunk_size=120, chunk_overlap=20))
    assert len(all_chunks) > len(docs)
