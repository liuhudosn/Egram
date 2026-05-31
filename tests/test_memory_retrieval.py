import sys
sys.path.insert(0, '/mnt/e/ai记忆系统/memory-core')
import pytest
from app.memory.schema import MemoryEntry
from app.memory.sqlite_store import SQLiteMemoryStore
from app.memory.retrieval import MemoryRetriever, RetrievalResult, detect_intent_kinds

def make_entry(**kwargs) -> MemoryEntry:
    defaults = dict(user_id="u1", kind="semantic", content="test content", source_type="test")
    defaults.update(kwargs)
    return MemoryEntry.create(**defaults)

@pytest.fixture
def store():
    return SQLiteMemoryStore(":memory:")

@pytest.fixture
def retriever(store):
    return MemoryRetriever(store)


# ---------------------------------------------------------------------------
# Stub store for retrieve_hot tests
# retrieve_hot calls store.search(query="", ...) which breaks FTS5.
# This stub bypasses FTS and returns entries directly from an in-memory list.
# ---------------------------------------------------------------------------

from typing import Any
from app.memory.store import MemoryStore
from app.memory.schema import MemoryEvent


class StubMemoryStore(MemoryStore):
    """Minimal in-memory store that does NOT use FTS; supports retrieve_hot tests."""

    def __init__(self) -> None:
        self._entries: dict[str, MemoryEntry] = {}

    def add(self, entry: MemoryEntry) -> MemoryEntry:
        self._entries[entry.id] = entry
        return entry

    def get(self, memory_id: str) -> MemoryEntry | None:
        return self._entries.get(memory_id)

    def update(self, memory_id: str, actor: str = "system", **kwargs: Any) -> MemoryEntry:
        entry = self._entries[memory_id]
        updated = entry.model_copy(update=kwargs)
        self._entries[memory_id] = updated
        return updated

    def delete(self, memory_id: str, cascade: bool = True, actor: str = "system") -> list[str]:
        entry = self._entries.get(memory_id)
        if entry is not None:
            self._entries[memory_id] = entry.model_copy(update={"status": "deleted"})
        return [memory_id] if entry else []

    def search(
        self,
        query: str,
        user_id: str,
        project_id: str | None = None,
        kinds: list[str] | None = None,
        top_k: int = 10,
    ) -> list[MemoryEntry]:
        results = [
            e for e in self._entries.values()
            if e.user_id == user_id and e.status == "active"
        ]
        if project_id is not None:
            results = [e for e in results if e.project_id == project_id]
        if kinds:
            results = [e for e in results if e.kind in kinds]
        return results[:top_k]

    def list_events(self, memory_id: str) -> list[MemoryEvent]:
        return []

    def get_derived(self, memory_id: str) -> list[MemoryEntry]:
        return []


@pytest.fixture
def stub_store():
    return StubMemoryStore()

@pytest.fixture
def stub_retriever(stub_store):
    return MemoryRetriever(stub_store)


# ---------------------------------------------------------------------------
# 1. detect_intent_kinds — policy query
# ---------------------------------------------------------------------------

def test_detect_intent_kinds_policy():
    kinds = detect_intent_kinds("what is the project policy")
    assert "policy" in kinds or "decision" in kinds


# ---------------------------------------------------------------------------
# 2. detect_intent_kinds — failure/error query
# ---------------------------------------------------------------------------

def test_detect_intent_kinds_failure():
    kinds = detect_intent_kinds("what errors did we have")
    assert "failure_episode" in kinds


# ---------------------------------------------------------------------------
# 3. detect_intent_kinds — procedural query
# ---------------------------------------------------------------------------

def test_detect_intent_kinds_procedural():
    kinds = detect_intent_kinds("how to set up the database")
    assert "procedural" in kinds


# ---------------------------------------------------------------------------
# 4. detect_intent_kinds — no-match query returns empty list
# ---------------------------------------------------------------------------

def test_detect_intent_kinds_default():
    kinds = detect_intent_kinds("xyz123 nonsense")
    assert kinds == []


# ---------------------------------------------------------------------------
# 5. retrieve() returns a RetrievalResult with .entries and .scores
# ---------------------------------------------------------------------------

def test_retrieve_returns_result_type(store, retriever):
    entry = make_entry(content="sample retrieve result type check", user_id="u1")
    store.add(entry)
    result = retriever.retrieve("sample retrieve result type check", user_id="u1")
    assert isinstance(result, RetrievalResult)
    assert hasattr(result, "entries")
    assert hasattr(result, "scores")


# ---------------------------------------------------------------------------
# 6. retrieve() finds an entry whose content contains the query token
# ---------------------------------------------------------------------------

def test_retrieve_finds_matching(store, retriever):
    entry = make_entry(content="unique_token_xyz42", user_id="u1")
    store.add(entry)
    result = retriever.retrieve("unique_token_xyz42", user_id="u1")
    ids = [e.id for e in result.entries]
    assert entry.id in ids


# ---------------------------------------------------------------------------
# 7. retrieve() does not return deleted entries
# ---------------------------------------------------------------------------

def test_retrieve_excludes_deleted(store, retriever):
    entry = make_entry(content="deletable_retrieval_abc99", user_id="u1")
    store.add(entry)
    store.delete(entry.id)
    result = retriever.retrieve("deletable_retrieval_abc99", user_id="u1")
    ids = [e.id for e in result.entries]
    assert entry.id not in ids


# ---------------------------------------------------------------------------
# 8. retrieve() does not return quarantined entries
# ---------------------------------------------------------------------------

def test_retrieve_excludes_quarantine(store, retriever):
    entry = make_entry(content="quarantine_retrieval_test77", user_id="u1")
    store.add(entry)
    store.update(entry.id, status="quarantine")
    result = retriever.retrieve("quarantine_retrieval_test77", user_id="u1")
    ids = [e.id for e in result.entries]
    assert entry.id not in ids


# ---------------------------------------------------------------------------
# 9. retrieve() respects top_k limit
# ---------------------------------------------------------------------------

def test_retrieve_top_k(store, retriever):
    for i in range(10):
        e = make_entry(content=f"topk_retrieval_word token{i}", user_id="u1")
        store.add(e)
    result = retriever.retrieve("topk_retrieval_word", user_id="u1", top_k=3)
    assert len(result.entries) <= 3


# ---------------------------------------------------------------------------
# 10. RetrievalResult.scores has an entry for each returned memory_id
# ---------------------------------------------------------------------------

def test_retrieve_scores_populated(store, retriever):
    entry = make_entry(content="scores_populated_check_qq55", user_id="u1")
    store.add(entry)
    result = retriever.retrieve("scores_populated_check_qq55", user_id="u1")
    for e in result.entries:
        assert e.id in result.scores


# ---------------------------------------------------------------------------
# 11. retrieve_hot() returns entries with temperature="hot"
# ---------------------------------------------------------------------------

def test_retrieve_hot_returns_hot_temp(stub_store, stub_retriever):
    hot_entry = make_entry(
        content="hot temperature entry",
        user_id="u1",
        kind="semantic",
        temperature="hot",
    )
    cold_entry = make_entry(
        content="cold temperature entry",
        user_id="u1",
        kind="semantic",
        temperature="cold",
    )
    stub_store.add(hot_entry)
    stub_store.add(cold_entry)
    results = stub_retriever.retrieve_hot(user_id="u1")
    ids = [e.id for e in results]
    assert hot_entry.id in ids
    assert cold_entry.id not in ids


# ---------------------------------------------------------------------------
# 12. retrieve_hot() returns cache_friendly policy entries
# ---------------------------------------------------------------------------

def test_retrieve_hot_returns_cache_friendly_policy(stub_store, stub_retriever):
    policy_entry = make_entry(
        content="cache friendly policy entry",
        user_id="u1",
        kind="policy",
        temperature="warm",
        cache_friendly=True,
    )
    non_cache_entry = make_entry(
        content="non cache friendly semantic",
        user_id="u1",
        kind="semantic",
        temperature="warm",
        cache_friendly=True,
    )
    stub_store.add(policy_entry)
    stub_store.add(non_cache_entry)
    results = stub_retriever.retrieve_hot(user_id="u1")
    ids = [e.id for e in results]
    assert policy_entry.id in ids
    # semantic + cache_friendly is NOT in _HOT_CACHE_KINDS, so excluded
    assert non_cache_entry.id not in ids


# ---------------------------------------------------------------------------
# 13. retrieve_hot() result is sorted by memory_id
# ---------------------------------------------------------------------------

def test_retrieve_hot_sorted_by_id(stub_store, stub_retriever):
    entries = [
        make_entry(content="hot sorted entry", user_id="u1", temperature="hot")
        for _ in range(5)
    ]
    for e in entries:
        stub_store.add(e)
    results = stub_retriever.retrieve_hot(user_id="u1")
    ids = [e.id for e in results]
    assert ids == sorted(ids)


# ---------------------------------------------------------------------------
# 14. retrieve_hot() excludes deleted hot entries
# ---------------------------------------------------------------------------

def test_retrieve_hot_excludes_deleted(stub_store, stub_retriever):
    entry = make_entry(
        content="hot but deleted",
        user_id="u1",
        temperature="hot",
    )
    stub_store.add(entry)
    stub_store.delete(entry.id)
    results = stub_retriever.retrieve_hot(user_id="u1")
    ids = [e.id for e in results]
    assert entry.id not in ids


# ---------------------------------------------------------------------------
# 15. retrieve() respects explicit kinds filter
# ---------------------------------------------------------------------------

def test_retrieve_respects_kinds_filter(store, retriever):
    policy_entry = make_entry(
        content="kinds_filter_shared_content_zz88",
        user_id="u1",
        kind="policy",
    )
    episodic_entry = make_entry(
        content="kinds_filter_shared_content_zz88",
        user_id="u1",
        kind="episodic",
    )
    store.add(policy_entry)
    store.add(episodic_entry)
    result = retriever.retrieve(
        "kinds_filter_shared_content_zz88",
        user_id="u1",
        kinds=["policy"],
        auto_detect_kinds=False,
    )
    ids = [e.id for e in result.entries]
    assert policy_entry.id in ids
    assert episodic_entry.id not in ids
