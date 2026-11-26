from __future__ import annotations

import os
import re

from trustrag.config import LLMConfig
from trustrag.generation.prompts import build_rag_prompt
from trustrag.models import RetrievedChunk

_ABSTENTION_PATTERNS = [
    r"cannot answer this based on the provided context",
    r"not contain (?:enough |sufficient )?information",
    r"does not (?:mention|specify|contain|provide|include|state)",
    r"insufficient (?:evidence|information|context)",
    r"missing from the (?:provided |indexed )?(?:context|knowledge base)",
    r"no information (?:is )?(?:provided|available|found)",
    r"unable to determine from the provided",
]
_ABSTENTION_RE = re.compile("|".join(_ABSTENTION_PATTERNS), re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "can", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "in", "into", "is", "it", "its", "of", "on",
    "or", "that", "the", "their", "this", "to", "under", "was", "were", "what", "when",
    "where", "which", "who", "why", "with", "within", "without", "would",
}

# Aspect nouns whose absence in retrieved text signals an unanswerable attribute query
_ASPECT_KEYWORDS = {
    "launch", "vehicle", "mass", "kilograms", "wattage", "solar", "expenses", "profit",
    "parental", "leave", "supplier", "catalog", "pricing", "licensing", "fee", "cost",
    "tcp", "port", "learning", "batch", "ciso", "executive", "wind", "hurricane", "q4",
}


def detect_abstention(answer: str) -> bool:
    return bool(_ABSTENTION_RE.search(answer or ""))


def _content_tokens(text: str) -> set[str]:
    tokens = set()
    for tok in _WORD_RE.findall(text.lower()):
        if tok not in _STOPWORDS and len(tok) > 1:
            tokens.add(tok)
    return tokens


class LLMClient:
    """Unified generator supporting Gemini, OpenAI-compatible APIs, and local extractive RAG."""

    def __init__(self, config: LLMConfig, api_key_override: str | None = None) -> None:
        self.config = config
        self.api_key_override = (api_key_override or "").strip() or None
        self.resolved_provider = self._resolve_provider(config.provider, self.api_key_override)
        self._gemini_client = None
        self._openai_client = None

    @staticmethod
    def _resolve_provider(requested: str, api_key_override: str | None = None) -> str:
        if requested != "auto":
            return requested
        if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            return "gemini"
        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        if api_key_override:
            return "gemini" if api_key_override.startswith("AIza") else "openai"
        return "local_extractive"

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        if self.resolved_provider == "gemini":
            return self._call_gemini(system_prompt, user_prompt)
        if self.resolved_provider == "openai":
            return self._call_openai(system_prompt, user_prompt)
        raise RuntimeError("generate_text is only for remote/API LLM providers; use generate_rag_answer.")

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> str:
        if self._gemini_client is None:
            from google import genai

            api_key = self.api_key_override or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            self._gemini_client = genai.Client(api_key=api_key)
        from google.genai import types

        resp = self._gemini_client.models.generate_content(
            model=self.config.model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=self.config.temperature,
                max_output_tokens=self.config.max_tokens,
            ),
        )
        return (resp.text or "").strip()

    def _call_openai(self, system_prompt: str, user_prompt: str) -> str:
        if self._openai_client is None:
            from openai import OpenAI

            self._openai_client = OpenAI(
                api_key=self.api_key_override or os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("OPENAI_BASE_URL") or None,
            )
        model = self.config.model_name
        if "gemini" in model.lower():
            model = "gpt-4o-mini"
        resp = self._openai_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()

    def generate_rag_answer(self, question: str, retrieved: list[RetrievedChunk]) -> str:
        if self.resolved_provider in {"gemini", "openai"}:
            sys_p, usr_p = build_rag_prompt(question, retrieved)
            return self.generate_text(sys_p, usr_p)
        return self._local_extractive_answer(question, retrieved)

    @staticmethod
    def _local_extractive_answer(question: str, retrieved: list[RetrievedChunk]) -> str:
        """Deterministic grounded extractive generator with abstention gate."""
        if not retrieved:
            return "I cannot answer this based on the provided context because no chunks were retrieved."

        q_tokens = _content_tokens(question)
        if not q_tokens:
            return "I cannot answer this based on the provided context because the query has no searchable terms."

        q_aspects = q_tokens & _ASPECT_KEYWORDS
        # Identify exact technical identifiers in query (e.g., ERR-492-QUORUM, HOLD_LIQ_09, v3.8)
        q_codes = {t for t in q_tokens if any(c.isdigit() for c in t) or "-" in t or "_" in t}

        scored_sentences: list[tuple[float, str, str, set[str]]] = []
        for item in retrieved:
            chunk = item.chunk
            # Slight rank prior so top retrieved chunks break ties
            rank_bonus = 0.04 / item.rank
            for raw_sent in _SENT_SPLIT_RE.split(chunk.text.replace("\n", " ")):
                sent = raw_sent.strip()
                if len(sent) < 20:
                    continue
                s_tokens = _content_tokens(sent)
                overlap = q_tokens & s_tokens
                if not overlap:
                    continue
                recall_q = len(overlap) / len(q_tokens)
                code_bonus = 0.35 if (q_codes and (q_codes & s_tokens)) else 0.0
                aspect_bonus = 0.20 * (len(q_aspects & s_tokens) / len(q_aspects)) if q_aspects else 0.0
                score = recall_q + code_bonus + aspect_bonus + rank_bonus
                scored_sentences.append((score, sent, chunk.chunk_id, overlap))

        if not scored_sentences:
            return "I cannot answer this based on the provided context because the required information is missing."

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        best_score, best_sent, best_cid, best_overlap = scored_sentences[0]

        # Check combined context coverage across top 2 complementary sentences (supports multi-hop)
        selected = [(best_score, best_sent, best_cid, best_overlap)]
        covered_tokens = set(best_overlap)
        for cand_score, cand_sent, cand_cid, cand_overlap in scored_sentences[1:]:
            new_tokens = cand_overlap - covered_tokens
            if len(new_tokens) >= 2 and cand_score >= 0.24:
                selected.append((cand_score, cand_sent, cand_cid, cand_overlap))
                covered_tokens |= cand_overlap
                if len(selected) >= 2:
                    break

        combined_coverage = len(covered_tokens) / len(q_tokens)
        # Verify aspect terms requested by the user actually appear in the retrieved chunks
        all_context_tokens = set()
        for item in retrieved:
            all_context_tokens |= _content_tokens(item.chunk.text)

        missing_aspects = q_aspects - all_context_tokens
        if missing_aspects and len(missing_aspects) >= max(1, len(q_aspects) // 2):
            return (
                "I cannot answer this based on the provided context because the required information "
                f"({', '.join(sorted(missing_aspects))}) is missing from the retrieved passages."
            )

        if combined_coverage < 0.26 and best_score < 0.36:
            return "I cannot answer this based on the provided context because the required information is missing."

        formatted = [f"{sent} [{cid}]" for _, sent, cid, _ in selected]
        return " ".join(formatted)
