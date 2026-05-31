"""Provenance-tracking utilities for the AI Memory System.

Provides functions to trace lineage, find root ancestors, calculate cascade
impact, and validate derived_from references across MemoryEntry records.
"""
from __future__ import annotations

from typing import Any

from app.memory.schema import MemoryEntry, MemoryEvent
from app.memory.store import MemoryStore


# ---------------------------------------------------------------------------
# Module-level standalone functions
# ---------------------------------------------------------------------------


def build_lineage_tree(store: MemoryStore, memory_id: str) -> dict[str, Any]:
    """Return a recursive tree rooted at *memory_id*.

    Shape::

        {
            "id": "mem_...",
            "content_preview": "<first 80 chars>",
            "status": "active" | "quarantine" | "deleted",
            "children": [<same shape>, ...]
        }

    Children are all memories whose ``derived_from`` list contains *memory_id*,
    fetched via :py:meth:`MemoryStore.get_derived` and resolved recursively.
    """
    entry: MemoryEntry | None = store.get(memory_id)
    if entry is None:
        return {"id": memory_id, "content_preview": "", "status": "missing", "children": []}

    preview = (entry.content[:80] + "…") if len(entry.content) > 80 else entry.content
    children_entries: list[MemoryEntry] = store.get_derived(memory_id)
    children_trees: list[dict[str, Any]] = [
        build_lineage_tree(store, child.id) for child in children_entries
    ]

    return {
        "id": entry.id,
        "content_preview": preview,
        "status": entry.status,
        "children": children_trees,
    }


def find_roots(store: MemoryStore, memory_id: str) -> list[MemoryEntry]:
    """Walk ``derived_from`` links upward and return all root ancestors.

    A *root* is a :class:`~app.memory.schema.MemoryEntry` whose
    ``derived_from`` list is empty.  Cycles are handled safely via a visited
    set.

    Args:
        store: The :class:`~app.memory.store.MemoryStore` to query.
        memory_id: Starting memory id.

    Returns:
        List of root :class:`~app.memory.schema.MemoryEntry` objects (may
        include the entry itself if it has no parents).
    """
    visited: set[str] = set()
    roots: list[MemoryEntry] = []
    queue: list[str] = [memory_id]

    while queue:
        current_id = queue.pop()
        if current_id in visited:
            continue
        visited.add(current_id)

        entry: MemoryEntry | None = store.get(current_id)
        if entry is None:
            continue

        if not entry.derived_from:
            roots.append(entry)
        else:
            for parent_id in entry.derived_from:
                if parent_id not in visited:
                    queue.append(parent_id)

    return roots


def check_cascade_impact(store: MemoryStore, memory_id: str) -> list[str]:
    """Return ids of all memories that would be cascade-deleted with *memory_id*.

    Performs a breadth-first traversal of the derived-from DAG using
    :py:meth:`MemoryStore.get_derived`.  Does **not** delete anything.

    Args:
        store: The :class:`~app.memory.store.MemoryStore` to query.
        memory_id: The memory whose deletion impact is being assessed.

    Returns:
        Flat list of descendant memory ids (excludes *memory_id* itself).
    """
    visited: set[str] = set()
    queue: list[str] = [memory_id]
    impacted: list[str] = []

    while queue:
        current_id = queue.pop(0)
        if current_id in visited:
            continue
        visited.add(current_id)

        if current_id != memory_id:
            impacted.append(current_id)

        derived: list[MemoryEntry] = store.get_derived(current_id)
        for child in derived:
            if child.id not in visited:
                queue.append(child.id)

    return impacted


def validate_provenance(
    store: MemoryStore, entries: list[MemoryEntry]
) -> list[str]:
    """Check for broken ``derived_from`` references.

    An entry's ``derived_from`` id is considered *broken* when the referenced
    memory either does not exist in the store or has ``status="deleted"``.

    Args:
        store: The :class:`~app.memory.store.MemoryStore` to query.
        entries: The subset of entries to validate.

    Returns:
        List of human-readable error strings such as::

            "mem_abc has derived_from ref to missing mem_xyz"
            "mem_abc has derived_from ref to deleted mem_xyz"
    """
    errors: list[str] = []

    for entry in entries:
        for ref_id in entry.derived_from:
            ref: MemoryEntry | None = store.get(ref_id)
            if ref is None:
                errors.append(
                    f"{entry.id} has derived_from ref to missing {ref_id}"
                )
            elif ref.status == "deleted":
                errors.append(
                    f"{entry.id} has derived_from ref to deleted {ref_id}"
                )

    return errors


# ---------------------------------------------------------------------------
# ProvenanceTracker class — thin wrapper delegating to the functions above
# ---------------------------------------------------------------------------


class ProvenanceTracker:
    """Stateful wrapper around a :class:`~app.memory.store.MemoryStore` for
    provenance queries.

    All heavy logic lives in the module-level functions; this class merely
    binds a store instance so callers don't have to pass it on every call.
    """

    def __init__(self, store: MemoryStore) -> None:
        self._store: MemoryStore = store

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def lineage_tree(self, memory_id: str) -> dict[str, Any]:
        """Delegate to :func:`build_lineage_tree`."""
        return build_lineage_tree(self._store, memory_id)

    def roots(self, memory_id: str) -> list[MemoryEntry]:
        """Delegate to :func:`find_roots`."""
        return find_roots(self._store, memory_id)

    def cascade_impact(self, memory_id: str) -> list[str]:
        """Delegate to :func:`check_cascade_impact`."""
        return check_cascade_impact(self._store, memory_id)
