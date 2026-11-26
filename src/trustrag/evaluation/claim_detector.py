from __future__ import annotations

import json
import os
import re
from difflib import SequenceMatcher

from trustrag.config import LLMConfig
from trustrag.generation.llm_client import detect_abstention
from trustrag.models import ClaimStatus, ClaimVerification, RetrievedChunk

_CITATION_TAG_RE = re.compile(r"\[[A-Za-z0-9_:\-]+\]")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_SPLIT_RE = re.compile(r";\s+|,\s+(?:and|whereas|while)\s+", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_NUMBER_RE = re.compile(r"(?<!\w)[+-]?\d+(?:[.,]\d+)?%?")
_NEGATION_WORDS = {"no", "not", "never", "neither", "nor", "without", "zero", "cannot", "disabled", "lacked"}
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in",
    "is", "it", "its", "of", "on", "or", "that", "the", "their", "this", "to", "was",
    "were", "which", "with", "also", "then", "than",
}


def decompose_claims(answer: str) -> list[str]:
    """Split a generated answer into atomic factual claims (excluding abstention boilerplate)."""
    cleaned = _CITATION_TAG_RE.sub("", answer or "").strip()
    if not cleaned or detect_abstention(cleaned):
        return []

    claims: list[str] = []
    for sent in _SENT_SPLIT_RE.split(cleaned):
        sent = sent.strip()
        if not sent:
            continue
        clauses = _CLAUSE_SPLIT_RE.split(sent)
        for clause in clauses:
            c = clause.strip(" ,;.")
            if len(c.split()) >= 4:
                claims.append(c)
    if not claims and len(cleaned.split()) >= 2:
        claims.append(cleaned)
    return claims


def _content_tokens(text: str) -> set[str]:
    return {
        tok for tok in _WORD_RE.findall(text.lower())
        if tok not in _STOPWORDS and len(tok) > 1
    }


def _extract_numbers(text: str) -> set[str]:
    return {m.replace(",", "") for m in _NUMBER_RE.findall(text)}


class ClaimDetector:
    """Extracts atomic claims and verifies each against retrieved chunks."""

    def __init__(self, llm_config: LLMConfig, api_key_override: str | None = None) -> None:
        self.llm_config = llm_config
        self.api_key_override = (api_key_override or "").strip() or None
        self.resolved_judge = self._resolve_judge(llm_config.judge_provider, self.api_key_override)
        self._gemini_client = None
        self._openai_client = None

    @staticmethod
    def _resolve_judge(requested: str, api_key_override: str | None = None) -> str:
        if requested != "auto":
            return requested
        if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            return "gemini"
        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        if api_key_override:
            return "gemini" if api_key_override.startswith("AIza") else "openai"
        return "local_nli"

    def verify_answer(self, answer: str, retrieved: list[RetrievedChunk]) -> list[ClaimVerification]:
        if detect_abstention(answer):
            return []
        if self.resolved_judge in {"gemini", "openai"}:
            try:
                return self._verify_with_llm(answer, retrieved)
            except Exception:
                # Safe fallback to deterministic local verifier if API errors or returns malformed JSON
                pass
        return self._verify_locally(answer, retrieved)

    def _verify_with_llm(self, answer: str, retrieved: list[RetrievedChunk]) -> list[ClaimVerification]:
        context_str = "\n\n".join(f"[{r.chunk.chunk_id}]\n{r.chunk.text}" for r in retrieved)
        prompt = (
            "Decompose the Answer into atomic factual claims and verify EACH claim strictly against the Context.\n"
            "Return ONLY a JSON array of objects with keys:\n"
            '  "claim": string,\n'
            '  "status": "supported" | "unsupported" | "contradicted",\n'
            '  "confidence": float between 0 and 1,\n'
            '  "supporting_chunk_id": string or null,\n'
            '  "evidence_snippet": string or null,\n'
            '  "reason": short string.\n\n'
            f"Context:\n{context_str}\n\nAnswer:\n{answer}"
        )

        raw = ""
        if self.resolved_judge == "gemini":
            if self._gemini_client is None:
                from google import genai

                api_key = self.api_key_override or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
                self._gemini_client = genai.Client(api_key=api_key)
            resp = self._gemini_client.models.generate_content(
                model=self.llm_config.judge_model_name,
                contents=prompt,
            )
            raw = (resp.text or "").strip()
        else:
            if self._openai_client is None:
                from openai import OpenAI

                self._openai_client = OpenAI(
                    api_key=self.api_key_override or os.getenv("OPENAI_API_KEY"),
                    base_url=os.getenv("OPENAI_BASE_URL") or None,
                )
            model = self.llm_config.judge_model_name
            if "gemini" in model.lower():
                model = "gpt-4o-mini"
            resp = self._openai_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            raw = (resp.choices[0].message.content or "").strip()

        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
        parsed = json.loads(raw)
        return [ClaimVerification.model_validate(item) for item in parsed]

    def _verify_locally(self, answer: str, retrieved: list[RetrievedChunk]) -> list[ClaimVerification]:
        claims = decompose_claims(answer)
        if not claims:
            return []
        if not retrieved:
            return [
                ClaimVerification(
                    claim=c,
                    status=ClaimStatus.UNSUPPORTED,
                    confidence=0.95,
                    supporting_chunk_id=None,
                    evidence_snippet=None,
                    reason="No context chunks were retrieved to verify this claim.",
                )
                for c in claims
            ]

        # Build sentence index across all retrieved chunks
        context_sentences: list[tuple[str, str]] = []
        for item in retrieved:
            for sent in _SENT_SPLIT_RE.split(item.chunk.text.replace("\n", " ")):
                s = sent.strip()
                if s:
                    context_sentences.append((item.chunk.chunk_id, s))
            context_sentences.append((item.chunk.chunk_id, item.chunk.text.replace("\n", " ")))

        results: list[ClaimVerification] = []
        for claim in claims:
            results.append(self._verify_single_claim_locally(claim, context_sentences))
        return results

    @staticmethod
    def _verify_single_claim_locally(
        claim: str,
        context_sentences: list[tuple[str, str]],
    ) -> ClaimVerification:
        c_tokens = _content_tokens(claim)
        c_nums = _extract_numbers(claim)
        c_neg = len(set(_WORD_RE.findall(claim.lower())) & _NEGATION_WORDS) > 0

        best_chunk_id: str | None = None
        best_sent = ""
        best_sim = -1.0
        best_token_cov = 0.0

        for cid, sent in context_sentences:
            s_tokens = _content_tokens(sent)
            if not c_tokens or not s_tokens:
                continue
            token_cov = len(c_tokens & s_tokens) / len(c_tokens)
            seq_sim = SequenceMatcher(None, claim.lower(), sent.lower()).ratio()
            combined = 0.72 * token_cov + 0.28 * seq_sim
            if combined > best_sim:
                best_sim = combined
                best_token_cov = token_cov
                best_chunk_id = cid
                best_sent = sent

        if best_chunk_id is None or best_token_cov < 0.35:
            return ClaimVerification(
                claim=claim,
                status=ClaimStatus.UNSUPPORTED,
                confidence=round(max(0.55, 1.0 - max(best_token_cov, 0.0)), 3),
                supporting_chunk_id=best_chunk_id,
                evidence_snippet=best_sent[:220] if best_sent else None,
                reason=f"Low lexical/semantic support in retrieved context (token coverage {best_token_cov:.2f}).",
            )

        s_nums = _extract_numbers(best_sent)
        s_neg = len(set(_WORD_RE.findall(best_sent.lower())) & _NEGATION_WORDS) > 0

        # Check numeric mismatch on high-overlap sentence (e.g. wrong latency/percentage/version)
        missing_nums = c_nums - s_nums
        if missing_nums and s_nums and best_token_cov >= 0.45:
            return ClaimVerification(
                claim=claim,
                status=ClaimStatus.CONTRADICTED,
                confidence=0.86,
                supporting_chunk_id=best_chunk_id,
                evidence_snippet=best_sent[:220],
                reason=f"Numeric mismatch: claim states {sorted(missing_nums)} whereas context states {sorted(s_nums)}.",
            )

        if missing_nums and not s_nums:
            return ClaimVerification(
                claim=claim,
                status=ClaimStatus.UNSUPPORTED,
                confidence=0.82,
                supporting_chunk_id=best_chunk_id,
                evidence_snippet=best_sent[:220],
                reason=f"Claim introduces unverified numeric values {sorted(missing_nums)} absent from context.",
            )

        # Polarity inversion check when sentence strongly overlaps
        if c_neg != s_neg and best_token_cov >= 0.55:
            return ClaimVerification(
                claim=claim,
                status=ClaimStatus.CONTRADICTED,
                confidence=0.80,
                supporting_chunk_id=best_chunk_id,
                evidence_snippet=best_sent[:220],
                reason="Negation/polarity conflict detected against the best-matching context sentence.",
            )

        if best_token_cov >= 0.55 or best_sim >= 0.52:
            return ClaimVerification(
                claim=claim,
                status=ClaimStatus.SUPPORTED,
                confidence=round(min(0.98, 0.55 + 0.45 * best_sim), 3),
                supporting_chunk_id=best_chunk_id,
                evidence_snippet=best_sent[:220],
                reason="Claim aligns with retrieved evidence passage.",
            )

        return ClaimVerification(
            claim=claim,
            status=ClaimStatus.UNSUPPORTED,
            confidence=0.68,
            supporting_chunk_id=best_chunk_id,
            evidence_snippet=best_sent[:220],
            reason="Partial keyword match, but full claim could not be verified in retrieved chunks.",
        )
