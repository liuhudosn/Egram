import sys
sys.path.insert(0, '/mnt/e/ai记忆系统/memory-core')
import pytest
from app.memory.schema import MemoryEntry, MemoryEvent
from app.memory.sqlite_store import SQLiteMemoryStore

def make_entry(**kwargs) -> MemoryEntry:
    defaults = dict(user_id="u1", kind="semantic", content="test", source_type="test")
    defaults.update(kwargs)
    return MemoryEntry.create(**defaults)

@pytest.fixture
def store() -> SQLiteMemoryStore:
    return SQLiteMemoryStore(":memory:")


# ---------------------------------------------------------------------------
# 1. delete sets status to "deleted"
# ---------------------------------------------------------------------------

def test_delete_sets_status_deleted(store):
    entry = store.add(make_entry())
    store.delete(entry.id)
    result = store.get(entry.id)
    assert result is not None
    assert result.status == "deleted"


# ---------------------------------------------------------------------------
# 2. delete writes a "delete" event
# ---------------------------------------------------------------------------

def test_delete_writes_event(store):
    entry = store.add(make_entry())
    store.delete(entry.id)
    events = store.list_events(entry.id)
    event_types = [e.event_type for e in events]
    assert "delete" in event_types


# ---------------------------------------------------------------------------
# 3. delete returns a list containing the deleted id
# ---------------------------------------------------------------------------

def test_delete_returns_id_list(store):
    entry = store.add(make_entry())
    deleted_ids = store.delete(entry.id)
    assert isinstance(deleted_ids, list)
    assert entry.id in deleted_ids


# ---------------------------------------------------------------------------
# 4. cascade=True deletes derived entries
# ---------------------------------------------------------------------------

def test_delete_cascade_true(store):
    a = store.add(make_entry(content="parent"))
    b = store.add(make_entry(content="child", derived_from=[a.id]))
    store.delete(a.id, cascade=True)
    assert store.get(b.id).status == "deleted"


# ---------------------------------------------------------------------------
# 5. cascade=False leaves derived entries intact
# ---------------------------------------------------------------------------

def test_delete_cascade_false(store):
    a = store.add(make_entry(content="parent"))
    b = store.add(make_entry(content="child", derived_from=[a.id]))
    store.delete(a.id, cascade=False)
    assert store.get(b.id).status == "active"


# ---------------------------------------------------------------------------
# 6. cascade delete writes a "delete" event for the derived entry
# ---------------------------------------------------------------------------

def test_cascade_writes_event_for_derived(store):
    a = store.add(make_entry(content="parent"))
    b = store.add(make_entry(content="child", derived_from=[a.id]))
    store.delete(a.id, cascade=True)
    events = store.list_events(b.id)
    event_types = [e.event_type for e in events]
    assert "delete" in event_types


# ---------------------------------------------------------------------------
# 7. deleted entry does not appear in search results
# ---------------------------------------------------------------------------

def test_deleted_entry_not_in_search(store):
    entry = store.add(make_entry(content="uniqueword_alpha"))
    store.delete(entry.id)
    results = store.search("uniqueword_alpha", user_id="u1")
    ids = [r.id for r in results]
    assert entry.id not in ids


# ---------------------------------------------------------------------------
# 8. cascade-deleted derived entry does not appear in search results
# ---------------------------------------------------------------------------

def test_cascade_deleted_not_in_search(store):
    a = store.add(make_entry(content="parent_beta"))
    b = store.add(make_entry(content="child_beta", derived_from=[a.id]))
    store.delete(a.id, cascade=True)
    results = store.search("child_beta", user_id="u1")
    ids = [r.id for r in results]
    assert b.id not in ids


# ---------------------------------------------------------------------------
# 9. multi-level cascade deletes the full chain A -> B -> C
# ---------------------------------------------------------------------------

def test_multi_level_cascade(store):
    a = store.add(make_entry(content="level_a"))
    b = store.add(make_entry(content="level_b", derived_from=[a.id]))
    c = store.add(make_entry(content="level_c", derived_from=[b.id]))
    store.delete(a.id, cascade=True)
    assert store.get(a.id).status == "deleted"
    assert store.get(b.id).status == "deleted"
    assert store.get(c.id).status == "deleted"


# ---------------------------------------------------------------------------
# 10. delete with cascade returns all cascaded ids (A, B, C)
# ---------------------------------------------------------------------------

def test_delete_returns_all_cascaded_ids(store):
    a = store.add(make_entry(content="chain_a"))
    b = store.add(make_entry(content="chain_b", derived_from=[a.id]))
    c = store.add(make_entry(content="chain_c", derived_from=[b.id]))
    deleted_ids = store.delete(a.id, cascade=True)
    assert a.id in deleted_ids
    assert b.id in deleted_ids
    assert c.id in deleted_ids


# ---------------------------------------------------------------------------
# 11. quarantined entry does not appear in search results
# ---------------------------------------------------------------------------

def test_quarantine_not_in_search(store):
    entry = store.add(make_entry(content="uniqueword_gamma"))
    store.update(entry.id, status="quarantine")
    results = store.search("uniqueword_gamma", user_id="u1")
    ids = [r.id for r in results]
    assert entry.id not in ids


# ---------------------------------------------------------------------------
# 12. deleting a non-existent id is graceful and returns an empty list
# ---------------------------------------------------------------------------

def test_delete_nonexistent_graceful(store):
    result = store.delete("no-such-id")
    assert result == []
