from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from app.memory.injection import InjectionResult


def estimate_tokens(text: str) -> int:
    """Rough estimate: len(text) // 4. Returns 0 for empty string."""
    if not text:
        return 0
    return len(text) // 4


@dataclass
class InjectionRecord:
    timestamp: str
    query: str
    estimated_tokens: int
    hot_count: int
    retrieved_count: int
    user_id: str = ""


class CostTracker:
    def __init__(self) -> None:
        self._records: list[InjectionRecord] = []

    def record_injection(
        self,
        query: str,
        estimated_tokens: int,
        hot_count: int,
        retrieved_count: int,
        user_id: str = "",
    ) -> InjectionRecord:
        """Create and store an InjectionRecord. Return it."""
        record = InjectionRecord(
            timestamp=datetime.now(timezone.utc).isoformat(),
            query=query,
            estimated_tokens=estimated_tokens,
            hot_count=hot_count,
            retrieved_count=retrieved_count,
            user_id=user_id,
        )
        self._records.append(record)
        return record

    def get_stats(self) -> dict[str, Any]:
        """Return dict with aggregated injection metrics.

        Keys: total_injections, total_tokens, avg_tokens, max_tokens,
              min_tokens, total_hot, total_retrieved.
        Returns zeros if no records.
        """
        if not self._records:
            return {
                "total_injections": 0,
                "total_tokens": 0,
                "avg_tokens": 0.0,
                "max_tokens": 0,
                "min_tokens": 0,
                "total_hot": 0,
                "total_retrieved": 0,
            }

        token_counts = [r.estimated_tokens for r in self._records]
        total_tokens = sum(token_counts)

        return {
            "total_injections": len(self._records),
            "total_tokens": total_tokens,
            "avg_tokens": total_tokens / len(self._records),
            "max_tokens": max(token_counts),
            "min_tokens": min(token_counts),
            "total_hot": sum(r.hot_count for r in self._records),
            "total_retrieved": sum(r.retrieved_count for r in self._records),
        }

    def get_records(self, limit: int = 100) -> list[InjectionRecord]:
        """Return last N records, most recent first."""
        return list(reversed(self._records[-limit:]))

    def reset(self) -> None:
        """Clear all records."""
        self._records.clear()


_default_tracker = CostTracker()


def get_default_tracker() -> CostTracker:
    return _default_tracker
