import sys
sys.path.insert(0, '/mnt/e/ai记忆系统/memory-core')
import pytest
from datetime import datetime
from pydantic import ValidationError
from app.memory.schema import MemoryEntry, MemoryEvent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _minimal_entry(**kwargs) -> MemoryEntry:
    """Return a MemoryEntry built via create() with required fields only."""
    defaults = dict(
        user_id="user_123",
        kind="semantic",
        content="test content",
        source_type="test",
    )
    defaults.update(kwargs)
    return MemoryEntry.create(**defaults)


def _minimal_event(**kwargs) -> MemoryEvent:
    """Return a MemoryEvent built via create() with required fields only."""
    defaults = dict(
        memory_id="mem_abc",
        event_type="create",
        actor="system",
        payload={},
    )
    defaults.update(kwargs)
    return MemoryEvent.create(**defaults)


# ---------------------------------------------------------------------------
# MemoryEntry tests
# ---------------------------------------------------------------------------

def test_memory_entry_create_generates_id():
    entry = _minimal_entry()
    assert entry.id.startswith("mem_")


def test_memory_entry_create_sets_timestamps():
    entry = _minimal_entry()
    assert isinstance(entry.created_at, datetime)
    assert isinstance(entry.updated_at, datetime)


@pytest.mark.parametrize("kind", [
    "semantic",
    "episodic",
    "procedural",
    "policy",
    "preference",
    "decision",
    "failure_episode",
])
def test_memory_entry_all_kinds(kind):
    entry = _minimal_entry(kind=kind)
    assert entry.kind == kind


def test_memory_entry_invalid_kind():
    with pytest.raises(ValidationError):
        _minimal_entry(kind="invalid")


@pytest.mark.parametrize("temperature", ["hot", "warm", "cold"])
def test_memory_entry_temperature_values(temperature):
    entry = _minimal_entry(temperature=temperature)
    assert entry.temperature == temperature


def test_memory_entry_invalid_temperature():
    with pytest.raises(ValidationError):
        _minimal_entry(temperature="freezing")


@pytest.mark.parametrize("status", ["active", "quarantine", "deleted"])
def test_memory_entry_status_values(status):
    entry = _minimal_entry(status=status)
    assert entry.status == status


def test_memory_entry_invalid_status():
    with pytest.raises(ValidationError):
        _minimal_entry(status="archived")


@pytest.mark.parametrize("confidence,should_raise", [
    (0.0, False),
    (1.0, False),
    (-0.1, True),
    (1.1, True),
])
def test_memory_entry_confidence_bounds(confidence, should_raise):
    if should_raise:
        with pytest.raises(ValidationError):
            _minimal_entry(confidence=confidence)
    else:
        entry = _minimal_entry(confidence=confidence)
        assert entry.confidence == confidence


def test_memory_entry_defaults():
    entry = _minimal_entry()
    assert entry.derived_from == []
    assert entry.status == "active"
    assert entry.temperature == "warm"
    assert entry.confidence == 0.7


def test_memory_entry_optional_fields():
    entry = _minimal_entry()
    assert entry.project_id is None
    assert entry.summary is None
    assert entry.source_id is None


# ---------------------------------------------------------------------------
# MemoryEvent tests
# ---------------------------------------------------------------------------

def test_memory_event_create_generates_id():
    event = _minimal_event()
    assert event.id.startswith("evt_")


@pytest.mark.parametrize("event_type", [
    "create",
    "update",
    "delete",
    "access",
    "supersede",
])
def test_memory_event_types(event_type):
    event = _minimal_event(event_type=event_type)
    assert event.event_type == event_type


def test_memory_event_invalid_type():
    with pytest.raises(ValidationError):
        _minimal_event(event_type="archive")
