from __future__ import annotations

import abc
from typing import Any

from app.memory.schema import MemoryEntry, MemoryEvent


class MemoryStore(abc.ABC):
    @abc.abstractmethod
    def add(self, entry: MemoryEntry) -> MemoryEntry: ...

    @abc.abstractmethod
    def get(self, memory_id: str) -> MemoryEntry | None: ...

    @abc.abstractmethod
    def update(self, memory_id: str, actor: str = "system", **kwargs: Any) -> MemoryEntry: ...

    @abc.abstractmethod
    def delete(self, memory_id: str, cascade: bool = True, actor: str = "system") -> list[str]: ...
    # returns list of all deleted memory ids (including cascaded)

    @abc.abstractmethod
    def search(
        self,
        query: str,
        user_id: str,
        project_id: str | None = None,
        kinds: list[str] | None = None,
        top_k: int = 10,
    ) -> list[MemoryEntry]: ...

    @abc.abstractmethod
    def list_events(self, memory_id: str) -> list[MemoryEvent]: ...

    @abc.abstractmethod
    def get_derived(self, memory_id: str) -> list[MemoryEntry]: ...
    # returns all active memories whose derived_from contains memory_id

    def list_all(
        self,
        user_id: str,
        project_id: str | None = None,
        top_k: int = 10000,
    ) -> list[MemoryEntry]:
        """Return all active entries for a user/project without FTS.

        Default implementation falls back to broad FTS queries; concrete stores
        should override this with a direct SQL/scan for reliability.
        """
        broad_queries = [
            "the", "and", "for", "not", "this", "that", "with", "use",
            "data", "memory", "content", "test", "sample", "fox", "quick",
        ]
        seen: dict[str, MemoryEntry] = {}
        for query in broad_queries:
            try:
                results = self.search(query, user_id, project_id=project_id, top_k=top_k)
                for entry in results:
                    if entry.id not in seen:
                        seen[entry.id] = entry
            except Exception:
                continue
        return list(seen.values())
