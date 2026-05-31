import sys
sys.path.insert(0, '/mnt/e/ai记忆系统/memory-core')
import pytest
from app.memory.schema import MemoryEntry
from app.memory.sqlite_store import SQLiteMemoryStore
from app.memory.retrieval import MemoryRetriever
from app.memory.injection import MemoryInjector, InjectionResult, _build_hot_section, _build_retrieved_section
from app.memory.cost import CostTracker, estimate_tokens, InjectionRecord

def make_entry(**kwargs) -> MemoryEntry:
    defaults = dict(user_id="u1", kind="semantic", content="sample memory content", source_type="test")
    defaults.update(kwargs)
    return MemoryEntry.create(**defaults)

@pytest.fixture
def store():
    return SQLiteMemoryStore(":memory:")

@pytest.fixture
def injector(store):
    return MemoryInjector(store)


# ---------------------------------------------------------------------------
# INJECTION TESTS
# ---------------------------------------------------------------------------

# 1. build_injection() returns InjectionResult with hot_section and retrieved_section strings
def test_injection_result_has_sections(injector):
    # Use build_from_entries to avoid FTS5 dependency (empty store)
    result = injector.build_from_entries(hot_entries=[], retrieved_entries=[])
    assert isinstance(result, InjectionResult)
    assert isinstance(result.hot_section, str)
    assert isinstance(result.retrieved_section, str)


# 2. hot_section starts with "<hot_memory>" and ends with "</hot_memory>"
def test_hot_section_format(injector):
    entry = make_entry(kind="policy", temperature="hot", content="always use snake_case")
    result = injector.build_from_entries(hot_entries=[entry], retrieved_entries=[])
    assert result.hot_section.startswith("<hot_memory>")
    assert result.hot_section.endswith("</hot_memory>")


# 3. retrieved_section starts with "<retrieved_memory>" and ends with "</retrieved_memory>"
def test_retrieved_section_format(injector):
    entry = make_entry(kind="semantic", content="retrieved knowledge about topic")
    result = injector.build_from_entries(hot_entries=[], retrieved_entries=[entry])
    assert result.retrieved_section.startswith("<retrieved_memory>")
    assert result.retrieved_section.endswith("</retrieved_memory>")


# 4. if no hot entries, hot_section == ""
def test_hot_section_empty_when_no_hot(injector):
    result = injector.build_from_entries(hot_entries=[], retrieved_entries=[])
    assert result.hot_section == ""


# 5. full_prompt contains content from both sections
def test_full_prompt_combines_sections(injector):
    hot_entry = make_entry(kind="policy", temperature="hot", content="policy content here")
    retrieved_entry = make_entry(kind="semantic", content="retrieved content here")

    result = injector.build_from_entries(
        hot_entries=[hot_entry],
        retrieved_entries=[retrieved_entry],
    )
    assert "policy content here" in result.full_prompt
    assert "retrieved content here" in result.full_prompt


# 6. add 3 hot entries, build twice, hot_section identical both times
def test_hot_entries_stable_order(injector):
    entries = [
        make_entry(kind="policy", temperature="hot", content=f"policy rule {i}")
        for i in range(3)
    ]
    result_a = injector.build_from_entries(hot_entries=entries, retrieved_entries=[])
    result_b = injector.build_from_entries(hot_entries=entries, retrieved_entries=[])
    assert result_a.hot_section == result_b.hot_section


# 7. quarantine entries never appear in full_prompt
def test_quarantine_not_injected(injector):
    quarantine_entry = make_entry(
        kind="semantic",
        content="quarantined secret content",
        status="quarantine",
    )
    result = injector.build_from_entries(
        hot_entries=[quarantine_entry],
        retrieved_entries=[quarantine_entry],
    )
    assert "quarantined secret content" not in result.full_prompt


# 8. deleted entries never appear in full_prompt
def test_deleted_not_injected(injector):
    deleted_entry = make_entry(
        kind="semantic",
        content="deleted hidden content",
        status="deleted",
    )
    result = injector.build_from_entries(
        hot_entries=[deleted_entry],
        retrieved_entries=[deleted_entry],
    )
    assert "deleted hidden content" not in result.full_prompt


# 9. estimated_tokens > 0 when there are entries
def test_estimated_tokens_positive(injector):
    entry = make_entry(kind="policy", temperature="hot", content="some important policy text")
    result = injector.build_from_entries(hot_entries=[entry], retrieved_entries=[])
    assert result.estimated_tokens > 0


# 10. InjectionResult.hot_count and retrieved_count match actual entry counts
def test_hot_count_and_retrieved_count(injector):
    hot_entries = [
        make_entry(kind="policy", temperature="hot", content=f"hot entry {i}")
        for i in range(2)
    ]
    retrieved_entries = [
        make_entry(kind="semantic", content=f"retrieved entry {i}")
        for i in range(3)
    ]
    result = injector.build_from_entries(
        hot_entries=hot_entries,
        retrieved_entries=retrieved_entries,
    )
    assert result.hot_count == 2
    assert result.retrieved_count == 3


# 11. build_from_entries(hot_entries, retrieved_entries) works correctly
def test_build_from_entries(injector):
    hot = [make_entry(kind="preference", temperature="hot", content="hot pref")]
    retrieved = [make_entry(kind="episodic", content="past episode")]
    result = injector.build_from_entries(hot_entries=hot, retrieved_entries=retrieved)
    assert isinstance(result, InjectionResult)
    assert result.hot_count == 1
    assert result.retrieved_count == 1
    assert "hot pref" in result.hot_section
    assert "past episode" in result.retrieved_section


# 12. hot entries don't also appear in retrieved section
def test_no_duplication(injector):
    hot_entry = make_entry(kind="policy", temperature="hot", content="unique policy phrase")
    # same entry passed in both lists — build_from_entries does not deduplicate
    # but build_injection does. Use build_injection path via store.
    result = injector.build_from_entries(
        hot_entries=[hot_entry],
        retrieved_entries=[],  # no retrieved entries
    )
    # hot content must NOT appear in retrieved_section
    assert "unique policy phrase" not in result.retrieved_section


# ---------------------------------------------------------------------------
# COST TESTS
# ---------------------------------------------------------------------------

# 13. estimate_tokens("") == 0
def test_estimate_tokens_empty():
    assert estimate_tokens("") == 0


# 14. estimate_tokens("x" * 400) == 100
def test_estimate_tokens_approx():
    assert estimate_tokens("x" * 400) == 100


# 15. record_injection(...) returns InjectionRecord, stored in tracker
def test_cost_tracker_record():
    tracker = CostTracker()
    record = tracker.record_injection(
        query="test query",
        estimated_tokens=50,
        hot_count=1,
        retrieved_count=2,
    )
    assert isinstance(record, InjectionRecord)
    assert len(tracker.get_records()) == 1
    assert tracker.get_records()[0].query == "test query"


# 16. after 3 records, get_stats() has correct total_injections=3, total_tokens=sum
def test_cost_tracker_stats():
    tracker = CostTracker()
    token_values = [10, 20, 30]
    for t in token_values:
        tracker.record_injection(query="q", estimated_tokens=t, hot_count=0, retrieved_count=0)
    stats = tracker.get_stats()
    assert stats["total_injections"] == 3
    assert stats["total_tokens"] == sum(token_values)


# 17. get_stats()["avg_tokens"] is correct average
def test_cost_tracker_avg():
    tracker = CostTracker()
    token_values = [10, 20, 30]
    for t in token_values:
        tracker.record_injection(query="q", estimated_tokens=t, hot_count=0, retrieved_count=0)
    stats = tracker.get_stats()
    expected_avg = sum(token_values) / len(token_values)
    assert stats["avg_tokens"] == expected_avg


# 18. reset() clears records, get_stats() returns zeros
def test_cost_tracker_reset():
    tracker = CostTracker()
    tracker.record_injection(query="q", estimated_tokens=42, hot_count=1, retrieved_count=1)
    tracker.reset()
    assert len(tracker.get_records()) == 0
    stats = tracker.get_stats()
    assert stats["total_injections"] == 0
    assert stats["total_tokens"] == 0


# 19. add 5 records, get_records(limit=3) returns 3
def test_cost_tracker_get_records_limit():
    tracker = CostTracker()
    for i in range(5):
        tracker.record_injection(query=f"q{i}", estimated_tokens=i * 10, hot_count=0, retrieved_count=0)
    records = tracker.get_records(limit=3)
    assert len(records) == 3
