import sys
sys.path.insert(0, '/mnt/e/ai记忆系统/memory-core')
import pytest
from app.memory.schema import MemoryEntry, MemoryEvent
from app.memory.sqlite_store import SQLiteMemoryStore

def make_entry(**kwargs) -> MemoryEntry:
    defaults = dict(user_id="u1", kind="semantic", content="test content", source_type="test")
    defaults.update(kwargs)
    return MemoryEntry.create(**defaults)

@pytest.fixture
def store() -> SQLiteMemoryStore:
    return SQLiteMemoryStore(":memory:")


# 1. add entry, get by id, fields match
def test_add_and_get(store):
    entry = make_entry(content="hello world", user_id="u1", kind="semantic")
    store.add(entry)
    result = store.get(entry.id)
    assert result is not None
    assert result.id == entry.id
    assert result.user_id == entry.user_id
    assert result.kind == entry.kind
    assert result.content == entry.content
    assert result.source_type == entry.source_type


# 2. get("no-such-id") returns None
def test_get_nonexistent(store):
    result = store.get("no-such-id")
    assert result is None


# 3. update content, check updated_at changed
def test_update_fields(store):
    entry = make_entry(content="original content")
    store.add(entry)
    original_updated_at = store.get(entry.id).updated_at

    updated = store.update(entry.id, content="updated content")

    assert updated.content == "updated content"
    assert updated.updated_at >= original_updated_at


# 4. after update, list_events includes update event
def test_update_writes_event(store):
    entry = make_entry()
    store.add(entry)
    store.update(entry.id, content="new content")

    events = store.list_events(entry.id)
    event_types = [e.event_type for e in events]
    assert "update" in event_types


# 5. after add, list_events returns event with event_type="create"
def test_add_writes_create_event(store):
    entry = make_entry()
    store.add(entry)

    events = store.list_events(entry.id)
    assert len(events) >= 1
    assert events[0].event_type == "create"


# 6. add entry with content "unique_keyword_xyz", search returns it
def test_search_finds_matching(store):
    entry = make_entry(content="unique_keyword_xyz", user_id="u1")
    store.add(entry)

    results = store.search("unique_keyword_xyz", user_id="u1")
    assert any(r.id == entry.id for r in results)


# 7. add entry, delete it, search no longer returns it
def test_search_active_only(store):
    entry = make_entry(content="deletable_content_abc", user_id="u1")
    store.add(entry)
    store.delete(entry.id)

    results = store.search("deletable_content_abc", user_id="u1")
    assert all(r.id != entry.id for r in results)


# 8. add semantic and episodic entries with same content, search with kinds=["semantic"] only returns semantic
def test_search_by_kind(store):
    semantic_entry = make_entry(content="shared_kind_content", user_id="u1", kind="semantic")
    episodic_entry = make_entry(content="shared_kind_content", user_id="u1", kind="episodic")
    store.add(semantic_entry)
    store.add(episodic_entry)

    results = store.search("shared_kind_content", user_id="u1", kinds=["semantic"])
    result_ids = [r.id for r in results]
    assert semantic_entry.id in result_ids
    assert episodic_entry.id not in result_ids


# 9. add 5 entries, search with top_k=3 returns at most 3
def test_search_top_k(store):
    for i in range(5):
        entry = make_entry(content=f"topk_content_word {i}", user_id="u1")
        store.add(entry)

    results = store.search("topk_content_word", user_id="u1", top_k=3)
    assert len(results) <= 3


# 10. entries from different users not mixed
def test_search_by_user_id(store):
    entry_u1 = make_entry(content="multiuser_content_xyz", user_id="u1")
    entry_u2 = make_entry(content="multiuser_content_xyz", user_id="u2")
    store.add(entry_u1)
    store.add(entry_u2)

    results_u1 = store.search("multiuser_content_xyz", user_id="u1")
    result_ids_u1 = [r.id for r in results_u1]
    assert entry_u1.id in result_ids_u1
    assert entry_u2.id not in result_ids_u1

    results_u2 = store.search("multiuser_content_xyz", user_id="u2")
    result_ids_u2 = [r.id for r in results_u2]
    assert entry_u2.id in result_ids_u2
    assert entry_u1.id not in result_ids_u2


# 11. multiple operations, events in chronological order
def test_list_events_ordered(store):
    entry = make_entry()
    store.add(entry)
    store.update(entry.id, content="first update")
    store.update(entry.id, content="second update")

    events = store.list_events(entry.id)
    assert len(events) >= 3
    for i in range(len(events) - 1):
        assert events[i].created_at <= events[i + 1].created_at


# 12. add two entries where B.derived_from=[A.id], get_derived(A.id) returns B
def test_get_derived(store):
    entry_a = make_entry(content="parent entry")
    store.add(entry_a)

    entry_b = make_entry(content="child entry", derived_from=[entry_a.id])
    store.add(entry_b)

    derived = store.get_derived(entry_a.id)
    derived_ids = [e.id for e in derived]
    assert entry_b.id in derived_ids
    assert entry_a.id not in derived_ids
