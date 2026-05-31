from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from app.memory.embedding import EmbeddingBackend, cosine_similarity
from app.memory.schema import MemoryEntry
from app.memory.store import MemoryStore

__all__ = [
    "RetrievalResult",
    "detect_intent_kinds",
    "MemoryRetriever",
]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_HOT_CACHE_KINDS: frozenset[str] = frozenset({"policy", "preference", "decision"})

_APPROX_CHARS_PER_TOKEN: int = 4

# (keywords, kinds) intent routing table — evaluated in order, first match wins
_INTENT_RULES: list[tuple[list[str], list[str]]] = [
    (
        ["project rules", "policy", "how do we", "best practice"],
        ["policy", "decision", "semantic"],
    ),
    (
        ["last time", "what did", "previous", "before"],
        ["episodic", "failure_episode"],
    ),
    (
        ["how to", "steps", "procedure", "process"],
        ["procedural"],
    ),
    (
        ["prefer", "like", "want", "style"],
        ["preference"],
    ),
    (
        ["failed", "error", "bug", "broke", "issue"],
        ["failure_episode"],
    ),
]


# ---------------------------------------------------------------------------
# RetrievalResult
# ---------------------------------------------------------------------------


@dataclass
class RetrievalResult:
    entries: list[MemoryEntry]
    scores: dict[str, float]  # memory_id -> final score
    query: str
    detected_kinds: list[str]  # kinds used for filtering
    token_counts: dict[str, int] = field(default_factory=dict)  # memory_id -> est tokens


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------


def _recency_score(entry: MemoryEntry, now: datetime, max_age_days: float) -> float:
    """Return 1 - (age_days / max_age_days), clamped to [0, 1].

    If max_age_days == 0 every entry is equally fresh, so return 1.0.
    Uses `created_at` as the age anchor.
    """
    if max_age_days == 0.0:
        return 1.0
    reference = entry.last_accessed_at or entry.created_at
    # Ensure both datetimes are comparable (strip tzinfo if needed)
    if now.tzinfo is not None and reference.tzinfo is None:
        reference = reference.replace(tzinfo=timezone.utc)
    elif now.tzinfo is None and reference.tzinfo is not None:
        now = now.replace(tzinfo=None)
    age_days = (now - reference).total_seconds() / 86400.0
    raw = 1.0 - (age_days / max_age_days)
    return max(0.0, min(1.0, raw))


def _access_frequency_score(entry: MemoryEntry, max_access_count: int) -> float:
    """Return entry.access_count / max_access_count.

    If max_access_count == 0 return 0.0 (no frequency signal available).
    """
    if max_access_count == 0:
        return 0.0
    return entry.access_count / max_access_count


def _compute_score(
    keyword_score: float,
    semantic_score: float,
    recency_score: float,
    confidence: float,
    access_freq_score: float,
) -> float:
    """Apply weighted retrieval formula:
        score = 0.40 * keyword_score
              + 0.25 * semantic_score
              + 0.15 * recency_score
              + 0.10 * confidence
              + 0.10 * access_freq_score
    """
    return (
        0.40 * keyword_score
        + 0.25 * semantic_score
        + 0.15 * recency_score
        + 0.10 * confidence
        + 0.10 * access_freq_score
    )


# ---------------------------------------------------------------------------
# Intent detection
# ---------------------------------------------------------------------------


def detect_intent_kinds(query: str) -> list[str]:
    """Return a list of memory kinds inferred from heuristic keyword matching.

    Matching is case-insensitive.  Returns an empty list when no rule fires
    (caller interprets empty as "all kinds").
    """
    lowered = query.lower()
    for keywords, kinds in _INTENT_RULES:
        if any(kw in lowered for kw in keywords):
            return list(kinds)
    return []


# ---------------------------------------------------------------------------
# Token estimation helper
# ---------------------------------------------------------------------------


def _estimate_tokens(entry: MemoryEntry) -> int:
    """Rough character-based token estimate for a MemoryEntry."""
    text = entry.content
    if entry.summary:
        text += " " + entry.summary
    return max(1, math.ceil(len(text) / _APPROX_CHARS_PER_TOKEN))


# ---------------------------------------------------------------------------
# MemoryRetriever
# ---------------------------------------------------------------------------


class MemoryRetriever:
    def __init__(
        self,
        store: MemoryStore,
        embedding_backend: EmbeddingBackend | None = None,
    ) -> None:
        self._store = store
        self._embedder = embedding_backend

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        user_id: str,
        project_id: str | None = None,
        kinds: list[str] | None = None,
        top_k: int = 10,
        auto_detect_kinds: bool = True,
    ) -> RetrievalResult:
        """Retrieve and rerank memories for *query*.

        Steps:
        1. Resolve effective kinds (explicit > auto-detected > all).
        2. Fetch 3× top_k from store for headroom during reranking.
        3. Score each entry with the weighted formula.
        4. Sort DESC by score, take top_k.
        5. Return RetrievalResult with per-entry token counts.
        """
        effective_kinds = self._resolve_kinds(query, kinds, auto_detect_kinds)

        candidates = self._store.search(
            query=query,
            user_id=user_id,
            project_id=project_id,
            kinds=effective_kinds if effective_kinds else None,
            top_k=top_k * 3,
        )

        scored = self._score_candidates(candidates, query=query)
        top_entries = sorted(candidates, key=lambda e: scored[e.id], reverse=True)[:top_k]

        token_counts = {e.id: _estimate_tokens(e) for e in top_entries}

        return RetrievalResult(
            entries=top_entries,
            scores={e.id: scored[e.id] for e in top_entries},
            query=query,
            detected_kinds=effective_kinds,
            token_counts=token_counts,
        )

    def retrieve_hot(
        self,
        user_id: str,
        project_id: str | None = None,
    ) -> list[MemoryEntry]:
        """Return all 'hot' or cache-friendly policy/preference/decision memories.

        Filters in Python after a broad store search so we pick up everything
        relevant without relying on FTS keyword matching.

        Quality rules:
        - status must be 'active'
        - temperature == 'hot'  OR  (cache_friendly AND kind in HOT_CACHE_KINDS)
        - Never includes quarantine or deleted entries
        - Sorted by memory_id for deterministic prompt-cache ordering
        """
        raw = self._store.search(
            query="",
            user_id=user_id,
            project_id=project_id,
            kinds=None,
            top_k=500,
        )
        filtered = [e for e in raw if self._is_hot_eligible(e)]
        return sorted(filtered, key=lambda e: e.id)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_kinds(
        self,
        query: str,
        kinds: list[str] | None,
        auto_detect: bool,
    ) -> list[str]:
        """Return the effective kinds list for a query."""
        if kinds is not None:
            return kinds
        if auto_detect:
            return detect_intent_kinds(query)
        return []

    def _score_candidates(
        self,
        candidates: list[MemoryEntry],
        query: str = "",
    ) -> dict[str, float]:
        """Compute final scores for all candidate entries."""
        if not candidates:
            return {}

        now = datetime.now(tz=timezone.utc)
        max_age_days = self._max_age_days(candidates, now)
        max_access = max(e.access_count for e in candidates)

        raw_kw_scores = self._keyword_scores(candidates)
        max_kw = max(raw_kw_scores.values()) if raw_kw_scores else 1.0

        semantic_scores: dict[str, float] = {}
        if self._embedder is not None and query:
            query_emb = self._embedder.embed(query)
            if query_emb is not None:
                for entry in candidates:
                    entry_emb = self._embedder.embed(entry.content[:500])
                    if entry_emb is not None:
                        semantic_scores[entry.id] = cosine_similarity(
                            query_emb.embedding, entry_emb.embedding
                        )

        scores: dict[str, float] = {}
        for entry in candidates:
            kw = raw_kw_scores.get(entry.id, 0.0) / (max_kw or 1.0)
            rec = _recency_score(entry, now, max_age_days)
            freq = _access_frequency_score(entry, max_access)
            scores[entry.id] = _compute_score(
                keyword_score=kw,
                semantic_score=semantic_scores.get(entry.id, 0.0),
                recency_score=rec,
                confidence=entry.confidence,
                access_freq_score=freq,
            )
        return scores

    def _keyword_scores(
        self,
        candidates: list[MemoryEntry],
    ) -> dict[str, float]:
        """Assign keyword scores: rank-0 = 1.0, rank-n = 1/(n+1)."""
        return {entry.id: 1.0 / (rank + 1) for rank, entry in enumerate(candidates)}

    def _max_age_days(
        self,
        candidates: list[MemoryEntry],
        now: datetime,
    ) -> float:
        """Return the maximum age in days across all candidates."""
        max_days = 0.0
        for entry in candidates:
            ref = entry.last_accessed_at or entry.created_at
            if now.tzinfo is not None and ref.tzinfo is None:
                ref = ref.replace(tzinfo=timezone.utc)
            elif now.tzinfo is None and ref.tzinfo is not None:
                ref = ref.replace(tzinfo=None)
            age = (now - ref).total_seconds() / 86400.0
            if age > max_days:
                max_days = age
        return max_days

    @staticmethod
    def _is_hot_eligible(entry: MemoryEntry) -> bool:
        """Return True if this entry qualifies for hot-memory injection."""
        if entry.status != "active":
            return False
        if entry.temperature == "hot":
            return True
        return entry.cache_friendly and entry.kind in _HOT_CACHE_KINDS
