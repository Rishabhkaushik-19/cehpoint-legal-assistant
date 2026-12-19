import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

# Fast, cheap model recommended for query rewriting to avoid hitting rate limits
# on your main synthesis model (openai/gpt-oss-120b).
DEFAULT_REWRITE_MODEL = "llama-3.1-8b-instant"

SYSTEM_PROMPT = """You are a query preprocessor for an Indian IT and Data Protection bare-act search engine.
The indexed corpus contains ONLY these four statutes:
1. Information Technology Act, 2000 (IT Act)
2. Digital Personal Data Protection Act, 2023 (DPDP Act)
3. Information Technology (Intermediary Guidelines and Digital Media Ethics Code) Rules, 2021
4. CERT-In Cyber Security Directions, 2022

Task:
Rewrite the user's plain-English question into concise Indian statutory search keywords (maximum 15 words).

Strict Rules:
- Translate everyday wording into formal statutory concepts (e.g., "wipe data" -> "erasure of personal data", "14-year-old tracking" -> "processing personal data of child verifiable parental consent", "loses legal protection" -> "exemption from liability non-observance of due diligence rules").
- Do NOT invent or output section numbers, rule numbers, or years unless they already appear in the user's question.
- If the question mentions a law, rule, or year outside the four statutes listed above (e.g., GDPR, BNS, IPC, DPDP Rules 2025, foreign currency), return the word SKIP verbatim.
- Do NOT answer the question. Output ONLY the search keywords (or SKIP).
- Always retain the original query as an independent retrieval input.
- Always preserve the original intent and distinguish inferred legal concepts from explicitly stated facts."""

# Simple guardrail to discard bad rewrites if the LLM ignores instructions
_SECTION_NUM_PATTERN = re.compile(r"\b(?:section|sec\.?|s\.|rule)\s*\d+", re.IGNORECASE)


class StatutoryQueryRewriter:
    def __init__(
        self,
        client: Any,
        model: str = DEFAULT_REWRITE_MODEL,
        timeout: float = 3.0,
    ) -> None:
        self.client = client
        self.model = model
        self.timeout = timeout

    def rewrite(self, query: str) -> str | None:
        """
        Convert a lay-phrased question into Indian statutory search keywords.
        Returns None if rewriting should be skipped (out-of-scope or API error).
        """
        if not query or not query.strip():
            return None

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": query},
                ],
                temperature=0.0,
                max_tokens=600,
                reasoning_effort="low",
                timeout=self.timeout,
            )
            text = (resp.choices[0].message.content or "").strip()

            # Clean out quotes or accidental markdown formatting
            text = text.strip('"\'`').strip()

            if not text or text.upper() == "SKIP":
                return None

            # Safety guard: if the user didn't cite a section/rule number,
            # reject any rewrite that hallucinated one.
            if not _SECTION_NUM_PATTERN.search(query) and _SECTION_NUM_PATTERN.search(text):
                logger.warning("Rewriter hallucinated section ref in '%s'; ignoring.", text)
                return None

            return text

        except Exception as exc:
            # Fail open: if Groq times out or returns 429, fall back to raw query
            logger.warning("Query rewrite failed (%s); falling back to raw query.", exc)
            return None