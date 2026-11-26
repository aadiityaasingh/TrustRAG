from __future__ import annotations

from trustrag.models import RetrievedChunk


def format_context_blocks(retrieved: list[RetrievedChunk]) -> str:
    blocks = []
    for item in retrieved:
        c = item.chunk
        blocks.append(f"[{c.chunk_id}] (Title: {c.doc_title})\n{c.text}")
    return "\n\n---\n\n".join(blocks)


def build_rag_prompt(question: str, retrieved: list[RetrievedChunk]) -> tuple[str, str]:
    """Build strict grounded system and user prompts for RAG answer generation."""
    system_prompt = (
        "You are a strictly grounded research assistant. Answer the user's question using ONLY facts "
        "explicitly stated in the provided context chunks.\n"
        "Rules:\n"
        "1. Cite supporting chunk IDs inline in square brackets like [doc_id::c0].\n"
        "2. Do NOT use outside knowledge, assumptions, or extrapolation.\n"
        "3. If the context does not contain enough information to answer the question—especially specific "
        "numbers, policies, dates, or attributes—respond clearly with: "
        "'I cannot answer this based on the provided context because the required information is missing.'\n"
        "4. Be concise, precise, and factual (2-4 sentences)."
    )
    context_str = format_context_blocks(retrieved) if retrieved else "(No chunks retrieved)"
    user_prompt = f"Context:\n{context_str}\n\nQuestion: {question}\n\nGrounded Answer:"
    return system_prompt, user_prompt
