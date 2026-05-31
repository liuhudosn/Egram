from __future__ import annotations

from dataclasses import dataclass

from app.memory.schema import MemoryEntry
from app.memory.store import MemoryStore
from app.memory.retrieval import MemoryRetriever, RetrievalResult

__all__ = [
    "InjectionResult",
    "MemoryInjector",
]

# ---------------------------------------------------------------------------
# InjectionResult
# ---------------------------------------------------------------------------


@dataclass
class InjectionResult:
    hot_section: str        # the <hot_memory>...</hot_memory> block (empty string if no hot entries)
    retrieved_section: str  # the <retrieved_memory>...</retrieved_memory> block
    full_prompt: str        # hot_section + "\n\n" + retrieved_section (stripped)
    estimated_tokens: int   # len(full_prompt) // 4
    hot_count: int
    retrieved_count: int


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

_ACTIVE_STATUSES: frozenset[str] = frozenset({"active"})


def _is_injectable(entry: MemoryEntry) -> bool:
    """Return True only for active entries; quarantine and deleted are excluded."""
    return entry.status in _ACTIVE_STATUSES


def _format_entry_line(index: int, entry: MemoryEntry, max_content_len: int = 200) -> str:
    """Return: '1. [kind] content_preview' — truncate content to max_content_len chars."""
    content = entry.content
    if len(content) > max_content_len:
        content = content[:max_content_len]
    return f"{index}. [{entry.kind}] {content}"


def _build_hot_section(hot_entries: list[MemoryEntry]) -> str:
    """Format hot entries as an XML-tagged block.

    Returns empty string if hot_entries is empty.
    Entries MUST be sorted by memory_id before calling.
    """
    if not hot_entries:
        return ""
    lines = [_format_entry_line(i + 1, e) for i, e in enumerate(hot_entries)]
    inner = "\n".join(lines)
    return f"<hot_memory>\n{inner}\n</hot_memory>"


def _build_retrieved_section(retrieved_entries: list[MemoryEntry]) -> str:
    """Format retrieved entries as an XML-tagged block.

    Returns empty string if retrieved_entries is empty.
    """
    if not retrieved_entries:
        return ""
    lines = [_format_entry_line(i + 1, e) for i, e in enumerate(retrieved_entries)]
    inner = "\n".join(lines)
    return f"<retrieved_memory>\n{inner}\n</retrieved_memory>"


def _assemble_full_prompt(hot_section: str, retrieved_section: str) -> str:
    """Concatenate the two sections, stripping trailing/leading whitespace."""
    parts = [s for s in (hot_section, retrieved_section) if s]
    return "\n\n".join(parts).strip()


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: len(text) // 4.

    Guarantees a strictly-positive count for any non-empty text so that
    InjectionResult.estimated_tokens > 0 whenever content is present.
    Returns 0 only for empty text.
    """
    if not text:
        return 0
    return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# MemoryInjector
# ---------------------------------------------------------------------------


class MemoryInjector:
    HOT_KINDS: frozenset[str] = frozenset({"policy", "preference", "decision"})

    def __init__(
        self,
        store: MemoryStore,
        retriever: MemoryRetriever | None = None,
    ) -> None:
        self._store = store
        self._retriever = retriever if retriever is not None else MemoryRetriever(store)

    def build_injection(
        self,
        query: str,
        user_id: str,
        project_id: str | None = None,
        top_k: int = 5,
    ) -> InjectionResult:
        """Build an InjectionResult for the given query context.

        Steps:
        1. Get hot entries via retriever.retrieve_hot().
        2. Sort hot entries by memory_id (stable cache order).
        3. Exclude hot entry ids from retrieved results to avoid duplication.
        4. Get retrieved entries via retriever.retrieve(..., top_k=top_k).
        5. Filter out any already in the hot set.
        6. Build sections and return InjectionResult.
        """
        hot_raw = self._retriever.retrieve_hot(user_id=user_id, project_id=project_id)
        hot_entries = sorted(
            (e for e in hot_raw if _is_injectable(e)),
            key=lambda e: e.id,
        )
        hot_ids: frozenset[str] = frozenset(e.id for e in hot_entries)

        retrieval_result: RetrievalResult = self._retriever.retrieve(
            query=query,
            user_id=user_id,
            project_id=project_id,
            top_k=top_k,
        )
        retrieved_entries = [
            e
            for e in retrieval_result.entries
            if _is_injectable(e) and e.id not in hot_ids
        ]

        return self.build_from_entries(
            hot_entries=hot_entries,
            retrieved_entries=retrieved_entries,
        )

    def build_from_entries(
        self,
        hot_entries: list[MemoryEntry],
        retrieved_entries: list[MemoryEntry],
    ) -> InjectionResult:
        """Build injection from pre-fetched entry lists.

        hot_entries are sorted by memory_id internally.
        retrieved_entries order is preserved (assumed already sorted by score).
        quarantine/deleted entries are filtered out.
        """
        clean_hot = sorted(
            (e for e in hot_entries if _is_injectable(e)),
            key=lambda e: e.id,
        )
        clean_retrieved = [e for e in retrieved_entries if _is_injectable(e)]

        hot_section = _build_hot_section(clean_hot)
        retrieved_section = _build_retrieved_section(clean_retrieved)
        full_prompt = _assemble_full_prompt(hot_section, retrieved_section)

        return InjectionResult(
            hot_section=hot_section,
            retrieved_section=retrieved_section,
            full_prompt=full_prompt,
            estimated_tokens=_estimate_tokens(full_prompt),
            hot_count=len(clean_hot),
            retrieved_count=len(clean_retrieved),
        )
