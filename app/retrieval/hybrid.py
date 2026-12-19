import re
import sqlite3
from typing import Any

from app.embeddings.encoder import EmbeddingService
from app.storage.qdrant_store import QdrantStore
from app.storage.sqlite_db import search_sections_fts

MIN_DENSE_SCORE_FLOOR = 0.6
NAMED_ACT_DENSE_FLOOR = 0.6  # relaxed gate when the query names exactly one act
MAX_DROP_FROM_TOP = 0.065
HYBRID_FLOOR_MARGIN = 0.02  # slack for sections that FTS also matched
FTS_ONLY_MAX_RANK = 3  # FTS-only sections must rank this high to be kept
CANDIDATE_LIMIT = 25          # widen the net for the reranker
RERANK_POOL_LIMIT = 25        # how many fused sections go to the cross-encoder
FTS_FILTER_POOL = 200       # over-fetch before filtering by act
RRF_K = 60.0
DENSE_WEIGHT = 1.0
FTS_WEIGHT = 1.25

SECTION_REF = re.compile(r"\b(?:section|sec\.?|s\.)\s*(\d+[A-Z]{0,2})\b", re.IGNORECASE)
ACRONYM_EXPANSIONS = [
    (re.compile(r"\bdpdp\b", re.IGNORECASE), "Digital Personal Data Protection Act 2023 (DPDP)"),
    (re.compile(r"\bit act\b", re.IGNORECASE), "Information Technology Act 2000 (IT Act)"),
    (re.compile(r"\bcert-?in\b", re.IGNORECASE), "CERT-In Indian Computer Emergency Response Team Directions 2022"),
]


# If the query names exactly one of these acts, retrieval is restricted to it.
ACT_HINTS = [
    (re.compile(r"\bdpdp\b|digital personal data protection", re.IGNORECASE), "dpdp-act-2023"),
    (re.compile(r"\bit act\b|information technology act", re.IGNORECASE), "it-act-2000"),
    (re.compile(r"intermediary (?:guidelines|rules)", re.IGNORECASE), "intermediary-rules-2021"),
    (re.compile(r"\bcert-?in\b", re.IGNORECASE), "certin-directions-2022"),
]

# Premises the corpus (Indian statutes, penalties in rupees) cannot support.
# Similarity scores can't catch these, so they are refused before any retrieval.
OUT_OF_SCOPE_PATTERNS = [
    re.compile(r"\b(?:euros?|eur|dollars?|usd|pounds?|gbp)\b|[€$£]", re.IGNORECASE),
]

Key = tuple[str, str]  # (act_slug, section_num)


def _unique_keys(hits: list[dict[str, Any]]) -> list[Key]:
    """One entry per section, in best-rank order."""
    return list(dict.fromkeys((h["act_slug"], h["section_num"]) for h in hits))

def _expand_query(query: str) -> str:
    expanded = query
    for pattern, replacement in ACRONYM_EXPANSIONS:
        expanded = pattern.sub(replacement, expanded)
    return expanded


def _detect_act(query: str) -> str | None:
    """Act slug if the query names exactly one known act, else None."""
    found = {slug for pattern, slug in ACT_HINTS if pattern.search(query)}
    return found.pop() if len(found) == 1 else None  # two acts named -> no filter


class HybridLegalRetriever:
    def __init__(
        self,
        conn: sqlite3.Connection,
        embedder: EmbeddingService,
        qdrant_store: QdrantStore,
        reranker: Any | None = None,
        rewriter: Any | None = None,
    ) -> None:
        self.conn = conn
        self.embedder = embedder
        self.qdrant = qdrant_store
        self.reranker = reranker
        self.rewriter = rewriter

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        act_slug_filter: str | None = None,
    ) -> dict[str, Any]:
        """Return between 0 and top_k sections; top_k is a ceiling, not a target."""
        raw_query = query

        # 1. Premise check: refuse foreign-currency questions with 0 API calls
        if any(p.search(raw_query) for p in OUT_OF_SCOPE_PATTERNS):
            return self._response([], 0.0, act_slug_filter, reason="foreign_currency")

        # 2. Explicit filter or detected act name
        if act_slug_filter is None:
            act_slug_filter = _detect_act(raw_query)
        gate_floor = NAMED_ACT_DENSE_FLOOR if act_slug_filter else MIN_DENSE_SCORE_FLOOR

        # 3. Expand acronyms only when no act filter is active
        search_query = _expand_query(raw_query) if not act_slug_filter else raw_query

        # 4. Find exact section refs on the RAW query before rewriting
        exact_keys = self._find_section_refs(raw_query, act_slug_filter)

        # 5. Rewrite only when no exact section ref is present
        rewritten_terms = None
        if self.rewriter and not exact_keys:
            rewritten_terms = self.rewriter.rewrite(raw_query)
            if rewritten_terms:
                # APPEND instead of replacing so original terms ("2025", "BNS", etc.) stay intact
                search_query = f"{search_query} {rewritten_terms}"

        q_vec = self.embedder.encode_query(search_query)
        dense_hits = self.qdrant.search_dense(
            q_vec, limit=CANDIDATE_LIMIT, act_slug=act_slug_filter
        )
        fts_keys = self._search_fts(search_query, act_slug_filter)

        dense_scores: dict[Key, float] = {}
        for h in dense_hits:
            key = (h["act_slug"], h["section_num"])
            dense_scores[key] = max(dense_scores.get(key, 0.0), h["dense_score"])
        top_dense = max(dense_scores.values(), default=0.0)

        passes_gate = top_dense >= gate_floor

        # Refusal gate: nothing semantically close and no section named
        if not passes_gate and not exact_keys:
            return self._response([], top_dense, act_slug_filter)

        rrf: dict[Key, float] = {}
        for weight, keys in (
            (DENSE_WEIGHT, _unique_keys(dense_hits)),
            (FTS_WEIGHT, fts_keys),
        ):
            for rank, key in enumerate(keys, start=1):
                rrf[key] = rrf.get(key, 0.0) + weight / (RRF_K + rank)

        selected = list(exact_keys)

        # A named section that only passed by reference gets no semantic padding
        if passes_gate:
            floor = max(gate_floor, top_dense - MAX_DROP_FROM_TOP)
            fts_rank = {key: i for i, key in enumerate(fts_keys, start=1)}

            for key in sorted(rrf, key=rrf.get, reverse=True):
                if key in selected:
                    continue
                score = dense_scores.get(key)
                if score is None:  # FTS only
                    keep = fts_rank[key] <= FTS_ONLY_MAX_RANK
                else:
                    keep = score >= floor or (
                        key in fts_rank
                        and score >= gate_floor - HYBRID_FLOOR_MARGIN
                    )
                if keep:
                    selected.append(key)

        # Load the wider pool first so the cross-encoder can reorder it
        pool_limit = RERANK_POOL_LIMIT if self.reranker else top_k
        candidates = []
        for key in selected[:pool_limit]:
            record = self._load_section(key)
            if record:
                record["dense_score"] = round(dense_scores.get(key, 0.0), 4)
                record["rrf_score"] = round(rrf.get(key, 0.0), 5)
                candidates.append(record)

        if self.reranker and candidates:
            # Always keep explicit section references (e.g. "Section 43A") pinned at the front
            exact_set = set(exact_keys)
            pinned = [c for c in candidates if (c["act_slug"], c["section_num"]) in exact_set]
            rest = [c for c in candidates if (c["act_slug"], c["section_num"]) not in exact_set]
            remaining = max(0, top_k - len(pinned))
            rerank_query = rewritten_terms or raw_query
            reranked_rest = (
                self.reranker.rerank(rerank_query, rest, top_k=remaining)
                if (rest and remaining > 0)
                else []
            )
            results = (pinned + reranked_rest)[:top_k]
        else:
            results = candidates[:top_k]

        return self._response(results, top_dense, act_slug_filter)

    def _search_fts(self, query: str, act_slug: str | None) -> list[Key]:
        limit = FTS_FILTER_POOL if act_slug else CANDIDATE_LIMIT
        hits = search_sections_fts(self.conn, query, limit=limit)
        if act_slug:
            hits = [h for h in hits if h["act_slug"] == act_slug]
        return _unique_keys(hits)[:CANDIDATE_LIMIT]

    def _find_section_refs(self, query: str, act_slug: str | None) -> list[Key]:
        keys: list[Key] = []
        for num in dict.fromkeys(n.upper() for n in SECTION_REF.findall(query)):
            sql = "SELECT act_slug, section_num FROM sections WHERE UPPER(section_num) = ?"
            params = [num]
            if act_slug:
                sql += " AND act_slug = ?"
                params.append(act_slug)
            sql += " ORDER BY act_slug"
            keys += [(r[0], r[1]) for r in self.conn.execute(sql, params)]
        return keys

    def _load_section(self, key: Key) -> dict[str, Any] | None:
        cursor = self.conn.execute(
            """
            SELECT s.act_slug, d.title AS act_title, s.chapter,
                   s.section_num, s.heading, s.body_text
            FROM sections s
            JOIN documents d ON s.act_slug = d.act_slug
            WHERE s.act_slug = ? AND s.section_num = ?
            """,
            key,
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return dict(zip((c[0] for c in cursor.description), row))

    @staticmethod
    def _response(
        sections: list[dict[str, Any]],
        top_dense: float,
        act_filter: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        return {
            "in_scope": bool(sections),
            "k_selected": len(sections),
            "top_dense_score": round(top_dense, 4),
            "act_filter": act_filter,
            "refusal_reason": reason,
            "sections": sections,
        }