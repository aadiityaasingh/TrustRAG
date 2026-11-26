from __future__ import annotations

import re

from trustrag.config import ChunkConfig
from trustrag.models import Chunk, Document

_WORD_SPAN_RE = re.compile(r"\S+")


def chunk_document(doc: Document, config: ChunkConfig) -> list[Chunk]:
    """Split a document into overlapping chunks while preserving exact character spans."""
    if config.chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if config.chunk_overlap < 0 or config.chunk_overlap >= config.chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    text = doc.text
    if not text.strip():
        return []

    chunks: list[Chunk] = []

    if config.unit == "chars":
        step = config.chunk_size - config.chunk_overlap
        idx = 0
        start = 0
        while start < len(text):
            end = min(start + config.chunk_size, len(text))
            snippet = text[start:end].strip()
            if snippet:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}::c{idx}",
                        doc_id=doc.doc_id,
                        doc_title=doc.title,
                        chunk_index=idx,
                        text=snippet,
                        start_char=start,
                        end_char=end,
                        word_count=len(snippet.split()),
                    )
                )
                idx += 1
            if end == len(text):
                break
            start += step
        return chunks

    # Word-level sliding window using regex spans so start_char/end_char stay exact
    word_matches = list(_WORD_SPAN_RE.finditer(text))
    if not word_matches:
        return []

    step = config.chunk_size - config.chunk_overlap
    idx = 0
    pos = 0
    total_words = len(word_matches)

    while pos < total_words:
        end_pos = min(pos + config.chunk_size, total_words)
        start_char = word_matches[pos].start()
        end_char = word_matches[end_pos - 1].end()
        snippet = text[start_char:end_char]
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}::c{idx}",
                doc_id=doc.doc_id,
                doc_title=doc.title,
                chunk_index=idx,
                text=snippet,
                start_char=start_char,
                end_char=end_char,
                word_count=end_pos - pos,
            )
        )
        idx += 1
        if end_pos == total_words:
            break
        pos += step

    return chunks


def chunk_documents(documents: list[Document], config: ChunkConfig) -> list[Chunk]:
    """Chunk an entire corpus of documents."""
    all_chunks: list[Chunk] = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc, config))
    return all_chunks
