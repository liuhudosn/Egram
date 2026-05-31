import sys, json
sys.path.insert(0, '/mnt/e/ai记忆系统/memory-core')
import pytest
from app.memory.sqlite_store import SQLiteMemoryStore
from app.memory.mcp_server import (
    _handle_search, _handle_write, _handle_delete, _handle_audit,
)
from app.memory.schema import MemoryEntry


@pytest.fixture
def store():
    return SQLiteMemoryStore(":memory:")


def parse(result: str) -> dict | list:
    return json.loads(result)


# ---------------------------------------------------------------------------
# memory.write
# ---------------------------------------------------------------------------

def test_write_returns_id(store):
    result = _handle_write(store, "semantic", "test content", "u1", None,
                           "test", 0.7, False, "warm", None)
    data = parse(result)
    assert isinstance(data, dict)
    assert "id" in data
    assert data["id"].startswith("mem_")


def test_write_kind_in_result(store):
    result = _handle_write(store, "semantic", "test content", "u1", None,
                           "test", 0.7, False, "warm", None)
    data = parse(result)
    assert data["kind"] == "semantic"


def test_write_invalid_kind(store):
    result = _handle_write(store, "invalid_kind", "c", "u1", None,
                           "test", 0.7, False, "warm", None)
    data = parse(result)
    assert "error" in data


@pytest.mark.parametrize("kind", [
    "semantic", "episodic", "procedural", "policy",
    "preference", "decision", "failure_episode",
])
def test_write_all_valid_kinds(store, kind):
    result = _handle_write(store, kind, f"content for {kind}", "u1", None,
                           "test", 0.7, False, "warm", None)
    data = parse(result)
    assert "error" not in data


def test_write_with_project_id(store):
    result = _handle_write(store, "semantic", "project content", "u1", "proj1",
                           "test", 0.7, False, "warm", None)
    data = parse(result)
    assert "id" in data
    assert data["id"].startswith("mem_")


def test_write_with_summary(store):
    result = _handle_write(store, "semantic", "content with summary", "u1", None,
                           "test", 0.7, False, "warm", "brief")
    data = parse(result)
    assert "error" not in data


# ---------------------------------------------------------------------------
# memory.search
# ---------------------------------------------------------------------------

def test_search_returns_list(store):
    result = _handle_search(store, "query", "u1", None, None, 5)
    data = parse(result)
    assert isinstance(data, list)


def test_search_finds_written(store):
    _handle_write(store, "semantic", "unique_keyword_abc123", "u1", None,
                  "test", 0.7, False, "warm", None)
    result = _handle_search(store, "unique_keyword_abc123", "u1", None, None, 5)
    data = parse(result)
    assert isinstance(data, list)
    assert len(data) >= 1
    contents = [entry["content"] for entry in data]
    assert any("unique_keyword_abc123" in c for c in contents)


def test_search_respects_kinds(store):
    _handle_write(store, "semantic", "alpha beta gamma delta", "u1", None,
                  "test", 0.7, False, "warm", None)
    _handle_write(store, "policy", "alpha beta gamma delta", "u1", None,
                  "test", 0.7, False, "warm", None)
    result = _handle_search(store, "alpha beta gamma delta", "u1", None, ["policy"], 10)
    data = parse(result)
    assert isinstance(data, list)
    for entry in data:
        assert entry["kind"] == "policy"


def test_search_respects_top_k(store):
    for i in range(5):
        _handle_write(store, "semantic", f"foxjump quick brown {i}", "u1", None,
                      "test", 0.7, False, "warm", None)
    result = _handle_search(store, "foxjump quick brown", "u1", None, None, 2)
    data = parse(result)
    assert isinstance(data, list)
    assert len(data) <= 2


def test_search_excludes_deleted(store):
    write_result = _handle_write(store, "semantic", "deletable_content_xyz", "u1", None,
                                 "test", 0.7, False, "warm", None)
    write_data = parse(write_result)
    entry_id = write_data["id"]
    _handle_delete(store, entry_id, False, "test")
    result = _handle_search(store, "deletable_content_xyz", "u1", None, None, 5)
    data = parse(result)
    assert isinstance(data, list)
    assert len(data) == 0


def test_search_empty_store(store):
    result = _handle_search(store, "anything", "u1", None, None, 5)
    data = parse(result)
    assert isinstance(data, list)
    assert len(data) == 0


# ---------------------------------------------------------------------------
# memory.delete
# ---------------------------------------------------------------------------

def test_delete_returns_deleted_ids(store):
    write_result = _handle_write(store, "semantic", "to be deleted", "u1", None,
                                 "test", 0.7, False, "warm", None)
    write_data = parse(write_result)
    entry_id = write_data["id"]
    result = _handle_delete(store, entry_id, False, "test")
    data = parse(result)
    assert "deleted_ids" in data
    assert entry_id in data["deleted_ids"]


def test_delete_count(store):
    write_result = _handle_write(store, "semantic", "count me out", "u1", None,
                                 "test", 0.7, False, "warm", None)
    write_data = parse(write_result)
    entry_id = write_data["id"]
    result = _handle_delete(store, entry_id, False, "test")
    data = parse(result)
    assert data["count"] > 0


def test_delete_cascade(store):
    # Write entry A via handler
    write_a = _handle_write(store, "semantic", "parent entry cascade", "u1", None,
                             "test", 0.7, False, "warm", None)
    a_id = parse(write_a)["id"]

    # Write entry B directly via store with derived_from=[a_id]
    b = MemoryEntry.create(
        user_id="u1",
        kind="semantic",
        content="derived entry cascade",
        source_type="test",
        derived_from=[a_id],
    )
    store.add(b)

    # Delete A with cascade=True
    result = _handle_delete(store, a_id, True, "test")
    data = parse(result)
    assert a_id in data["deleted_ids"]
    assert b.id in data["deleted_ids"]


def test_delete_nonexistent(store):
    result = _handle_delete(store, "mem_nonexistent", True, "test")
    data = parse(result)
    # Should not crash; either empty deleted_ids or count 0
    assert "deleted_ids" in data or "count" in data
    if "deleted_ids" in data:
        assert data["deleted_ids"] == []
    if "count" in data:
        assert data["count"] == 0


# ---------------------------------------------------------------------------
# memory.audit
# ---------------------------------------------------------------------------

def test_audit_returns_structure(store):
    result = _handle_audit(store, "u1", None, None)
    data = parse(result)
    assert isinstance(data, dict)
    assert "checks_run" in data
    assert "issue_count" in data
    assert "issues" in data


def test_audit_default_checks(store):
    result = _handle_audit(store, "u1", None, None)
    data = parse(result)
    assert len(data["checks_run"]) == 5


def test_audit_filtered_checks(store):
    result = _handle_audit(store, "u1", None, ["low_confidence"])
    data = parse(result)
    assert data["checks_run"] == ["low_confidence"]


def test_audit_finds_low_confidence(store):
    entry = MemoryEntry.create(
        user_id="u1",
        kind="semantic",
        content="low confidence entry",
        source_type="test",
        confidence=0.3,
    )
    store.add(entry)
    result = _handle_audit(store, "u1", None, ["low_confidence"])
    data = parse(result)
    assert data["issue_count"] >= 1
    checks = [issue["check"] for issue in data["issues"]]
    assert "low_confidence" in checks
