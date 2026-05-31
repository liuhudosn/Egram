import sys
sys.path.insert(0, '/mnt/e/ai记忆系统/memory-core')
import pytest
from app.memory.schema import MemoryEntry
from app.memory.sqlite_store import SQLiteMemoryStore
from app.memory.retrieval import MemoryRetriever
from app.memory.failure_episode import (
    FailureEpisodeData, format_failure_content, parse_failure_content,
    record_failure, recall_failures, summarize_failure,
)


@pytest.fixture
def store():
    return SQLiteMemoryStore(":memory:")


@pytest.fixture
def retriever(store):
    return MemoryRetriever(store)


def make_data(**kwargs):
    defaults = dict(
        task="run the migration",
        attempt="ran alembic upgrade head",
        failure_reason="missing env var DATABASE_URL",
        solution="set DATABASE_URL in .env before running",
        avoid_next="always check env vars before migration",
    )
    defaults.update(kwargs)
    return FailureEpisodeData(**defaults)


def test_format_content_contains_labels():
    content = format_failure_content(make_data())
    assert "任务：" in content
    assert "失败原因：" in content


def test_format_content_includes_task():
    data = make_data()
    content = format_failure_content(data)
    assert data.task in content


def test_format_content_includes_failure_reason():
    data = make_data()
    content = format_failure_content(data)
    assert data.failure_reason in content


def test_format_content_related_files():
    data = make_data(related_files=["a.py", "b.py"])
    content = format_failure_content(data)
    assert "a.py" in content


def test_format_empty_related():
    data = make_data()
    # should not raise
    content = format_failure_content(data)
    assert content is not None


def test_parse_recovers_task():
    data = make_data()
    parsed = parse_failure_content(format_failure_content(data))
    assert parsed["task"] == data.task


def test_parse_recovers_solution():
    data = make_data()
    parsed = parse_failure_content(format_failure_content(data))
    assert parsed["solution"] == data.solution


def test_parse_missing_field():
    parsed = parse_failure_content("任务：only task")
    assert parsed["failure_reason"] == ""


def test_record_failure_kind(store):
    entry = record_failure(store, make_data(), "u1")
    assert entry.kind == "failure_episode"


def test_record_failure_stored(store):
    entry = record_failure(store, make_data(), "u1")
    assert store.get(entry.id) is not None


def test_record_failure_temperature(store):
    entry = record_failure(store, make_data(), "u1")
    assert entry.temperature == "warm"


def test_recall_failures_returns_list(store, retriever):
    result = recall_failures(retriever, "migration", "u1")
    assert isinstance(result, list)


def test_recall_failures_finds_episode(store, retriever):
    record_failure(store, make_data(task="database migration error"), "u1")
    results = recall_failures(retriever, "database migration", "u1")
    assert len(results) > 0


def test_recall_failures_empty(store, retriever):
    result = recall_failures(retriever, "nonexistent query xyz", "u1")
    assert result == []


def test_summarize_failure(store):
    data = make_data()
    entry = record_failure(store, data, "u1")
    summary = summarize_failure(entry)
    assert "task" in summary
    assert summary["task"] == data.task
