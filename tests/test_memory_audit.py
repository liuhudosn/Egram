import sys
sys.path.insert(0, '/mnt/e/ai记忆系统/memory-core')
import pytest
from datetime import datetime, timezone, timedelta
from app.memory.schema import MemoryEntry
from app.memory.sqlite_store import SQLiteMemoryStore
from app.memory.audit import (
    MemoryAuditor, AuditReport, AuditIssue,
    _tokenize, _jaccard, _check_duplicates, _check_conflicts,
    _check_low_confidence, _check_stale, _check_quarantine,
)


def make_entry(**kwargs):
    defaults = dict(user_id="u1", kind="semantic", content="sample content for testing", source_type="test")
    defaults.update(kwargs)
    return MemoryEntry.create(**defaults)


@pytest.fixture
def store():
    return SQLiteMemoryStore(":memory:")


@pytest.fixture
def auditor(store):
    return MemoryAuditor(store)


# ---------------------------------------------------------------------------
# UNIT TESTS — tokenize and jaccard (no store)
# ---------------------------------------------------------------------------

def test_tokenize_basic():
    tokens = _tokenize("Hello World")
    assert "hello" in tokens
    assert "world" in tokens


def test_tokenize_filters_short():
    tokens = _tokenize("a b cd ef")
    assert "a" not in tokens
    assert "b" not in tokens
    # "cd" and "ef" are exactly 2 chars — should be included
    assert "cd" in tokens
    assert "ef" in tokens


def test_jaccard_identical():
    s = {"ab", "cd"}
    assert _jaccard(s, s) == 1.0


def test_jaccard_disjoint():
    assert _jaccard({"ab"}, {"cd"}) == 0.0


def test_jaccard_partial():
    a = {"ab", "cd", "ef"}
    b = {"cd", "ef", "gh"}
    # intersection = {"cd","ef"} (2), union = {"ab","cd","ef","gh"} (4) → 0.5
    assert _jaccard(a, b) == pytest.approx(0.5, abs=0.01)


def test_jaccard_empty():
    assert _jaccard(set(), set()) == 0.0


# ---------------------------------------------------------------------------
# DUPLICATE DETECTION (unit)
# ---------------------------------------------------------------------------

def test_check_duplicates_finds_pair():
    content = "the quick brown fox jumps over the lazy dog near the river bank"
    e1 = make_entry(content=content)
    e2 = make_entry(content=content)
    issues = _check_duplicates([e1, e2])
    assert len(issues) >= 1
    ids = {i for issue in issues for i in issue.memory_ids}
    assert e1.id in ids
    assert e2.id in ids


def test_check_duplicates_no_false_positive():
    e1 = make_entry(content="the quick brown fox jumps over the lazy dog")
    e2 = make_entry(content="completely unrelated zebra mountain climbing adventure")
    issues = _check_duplicates([e1, e2])
    assert len(issues) == 0


def test_check_duplicates_severity():
    content = "the quick brown fox jumps over the lazy dog near the river bank"
    e1 = make_entry(content=content)
    e2 = make_entry(content=content)
    issues = _check_duplicates([e1, e2])
    assert len(issues) >= 1
    assert issues[0].severity == "medium"


# ---------------------------------------------------------------------------
# CONFLICT DETECTION (unit)
# ---------------------------------------------------------------------------

def test_check_conflicts_finds_negation():
    # Entries share nouns (sqlite, use) but one negates — negation asymmetry triggers conflict.
    # Jaccard must exceed 0.40, so we pack shared words generously.
    shared = "prefer use sqlite database always project storage backend"
    e_a = make_entry(content=f"{shared} never use sqlite for production", kind="semantic")
    e_b = make_entry(content=f"{shared} always use sqlite for production", kind="semantic")
    issues = _check_conflicts([e_a, e_b])
    assert len(issues) >= 1
    assert issues[0].check == "conflict"


def test_check_conflicts_same_kind_only():
    # Two entries that would conflict, but in different kinds — no issue expected.
    shared = "prefer use sqlite database always project storage backend"
    e_a = make_entry(content=f"{shared} never use sqlite for production", kind="semantic")
    e_b = make_entry(content=f"{shared} always use sqlite for production", kind="episodic")
    issues = _check_conflicts([e_a, e_b])
    assert len(issues) == 0


def test_check_conflicts_severity():
    shared = "prefer use sqlite database always project storage backend"
    e_a = make_entry(content=f"{shared} never use sqlite for production", kind="semantic")
    e_b = make_entry(content=f"{shared} always use sqlite for production", kind="semantic")
    issues = _check_conflicts([e_a, e_b])
    assert len(issues) >= 1
    assert issues[0].severity == "high"


# ---------------------------------------------------------------------------
# LOW CONFIDENCE (unit)
# ---------------------------------------------------------------------------

def test_check_low_confidence_below():
    entry = make_entry(confidence=0.3)
    issues = _check_low_confidence([entry])
    assert len(issues) == 1
    assert issues[0].check == "low_confidence"


def test_check_low_confidence_above():
    entry = make_entry(confidence=0.8)
    issues = _check_low_confidence([entry])
    assert len(issues) == 0


# ---------------------------------------------------------------------------
# QUARANTINE (unit)
# ---------------------------------------------------------------------------

def test_check_quarantine_below():
    entry = make_entry(confidence=0.2)
    issues = _check_quarantine([entry])
    assert len(issues) == 1
    assert issues[0].check == "quarantine"
    assert issues[0].severity == "high"


def test_check_quarantine_above():
    entry = make_entry(confidence=0.4)
    issues = _check_quarantine([entry])
    assert len(issues) == 0


# ---------------------------------------------------------------------------
# STALE (unit — construct MemoryEntry with explicit old timestamps)
# ---------------------------------------------------------------------------

def test_check_stale_old_unaccessed():
    old = datetime.now(timezone.utc) - timedelta(days=100)
    entry = MemoryEntry(
        id="mem_stale_test",
        user_id="u1",
        kind="semantic",
        content="old content",
        source_type="test",
        created_at=old,
        updated_at=old,
        last_accessed_at=None,
        access_count=0,
        confidence=0.7,
        status="active",
        temperature="warm",
    )
    issues = _check_stale([entry])
    assert len(issues) == 1
    assert issues[0].check == "stale"


def test_check_stale_recent():
    now = datetime.now(timezone.utc)
    entry = MemoryEntry(
        id="mem_stale_recent",
        user_id="u1",
        kind="semantic",
        content="fresh content",
        source_type="test",
        created_at=now,
        updated_at=now,
        last_accessed_at=None,
        access_count=0,
        confidence=0.7,
        status="active",
        temperature="warm",
    )
    issues = _check_stale([entry])
    assert len(issues) == 0


def test_check_stale_accessed():
    old = datetime.now(timezone.utc) - timedelta(days=100)
    entry = MemoryEntry(
        id="mem_stale_accessed",
        user_id="u1",
        kind="semantic",
        content="old but accessed content",
        source_type="test",
        created_at=old,
        updated_at=old,
        last_accessed_at=None,
        access_count=5,
        confidence=0.7,
        status="active",
        temperature="warm",
    )
    issues = _check_stale([entry])
    assert len(issues) == 0


# ---------------------------------------------------------------------------
# AUDITOR INTEGRATION (uses store)
# ---------------------------------------------------------------------------

def test_audit_returns_report_type(auditor):
    report = auditor.audit("u1")
    assert isinstance(report, AuditReport)


def test_audit_summary_has_all_keys(auditor):
    report = auditor.audit("u1")
    summary = report.summary()
    expected_keys = {"duplicate", "conflict", "low_confidence", "stale", "quarantine"}
    assert set(summary.keys()) == expected_keys


def test_audit_by_check_filters(store, auditor):
    low_conf_entry = make_entry(confidence=0.3)
    store.add(low_conf_entry)
    report = auditor.audit("u1")
    lc_issues = report.by_check("low_confidence")
    assert len(lc_issues) >= 1
    assert all(issue.check == "low_confidence" for issue in lc_issues)


def test_audit_checks_filter(store, auditor):
    low_conf_entry = make_entry(confidence=0.3)
    store.add(low_conf_entry)
    report = auditor.audit("u1", checks=["low_confidence"])
    assert report.checks_run == ["low_confidence"]
    # Only low_confidence check was run — other check types should have no issues
    assert len(report.by_check("duplicate")) == 0
    assert len(report.by_check("stale")) == 0
    assert len(report.by_check("low_confidence")) >= 1


def test_audit_invalid_check_raises(auditor):
    with pytest.raises(ValueError):
        auditor.audit("u1", checks=["nonexistent"])


def test_audit_finds_duplicate_in_store(store, auditor):
    content = "the quick brown fox jumps over the lazy dog near the river bank today"
    e1 = make_entry(content=content)
    e2 = make_entry(content=content)
    store.add(e1)
    store.add(e2)
    report = auditor.audit("u1", checks=["duplicate"])
    dup_issues = report.by_check("duplicate")
    assert len(dup_issues) >= 1
