import sys, json
sys.path.insert(0, '/mnt/e/ai记忆系统/memory-core')
import pytest
from app.memory.schema import MemoryEntry
from app.memory.sqlite_store import SQLiteMemoryStore
from app.memory.consolidation import (
    SmallModelClient, OllamaClient, VLLMClient, OpenAICompatibleClient,
    ConsolidationDecision, ConsolidationResult, ConsolidationError,
    MemoryConsolidator, create_model_client,
)


class MockClient(SmallModelClient):
    def __init__(self, response: str) -> None:
        self._response = response

    def chat(self, messages, max_tokens=512):
        return self._response

    @property
    def model_name(self) -> str:
        return "mock"


def make_entry(**kwargs):
    defaults = dict(user_id="u1", kind="semantic", content="test content about database", source_type="test")
    defaults.update(kwargs)
    return MemoryEntry.create(**defaults)


@pytest.fixture
def store():
    return SQLiteMemoryStore(":memory:")


# ---------------------------------------------------------------------------
# ConsolidationDecision tests
# ---------------------------------------------------------------------------

def test_decision_creation():
    d = ConsolidationDecision(action="merge", merged_content="merged", reasoning="test")
    assert d.action == "merge"
    assert d.merged_content == "merged"
    assert d.reasoning == "test"


def test_decision_keep_both():
    d = ConsolidationDecision(action="keep_both", merged_content="", reasoning="distinct")
    assert d.action == "keep_both"


# ---------------------------------------------------------------------------
# MockClient tests
# ---------------------------------------------------------------------------

def test_mock_client_chat():
    client = MockClient("hello")
    result = client.chat([{"role": "user", "content": "hi"}])
    assert result == "hello"


# ---------------------------------------------------------------------------
# consolidate_pair tests
# ---------------------------------------------------------------------------

def test_consolidate_merge_decision(store):
    response = '{"action":"merge","merged_content":"combined","reasoning":"test"}'
    consolidator = MemoryConsolidator(store, MockClient(response))
    entry_a = make_entry(content="database usage for storage")
    entry_b = make_entry(content="using database for data storage")
    decision = consolidator.consolidate_pair(entry_a, entry_b)
    assert decision.action == "merge"


def test_consolidate_merge_content(store):
    response = '{"action":"merge","merged_content":"combined","reasoning":"test"}'
    consolidator = MemoryConsolidator(store, MockClient(response))
    entry_a = make_entry(content="database usage for storage")
    entry_b = make_entry(content="using database for data storage")
    decision = consolidator.consolidate_pair(entry_a, entry_b)
    assert decision.merged_content == "combined"


def test_consolidate_keep_both(store):
    response = '{"action":"keep_both","merged_content":"","reasoning":"distinct"}'
    consolidator = MemoryConsolidator(store, MockClient(response))
    entry_a = make_entry()
    entry_b = make_entry()
    decision = consolidator.consolidate_pair(entry_a, entry_b)
    assert decision.action == "keep_both"


def test_consolidate_supersede_a(store):
    response = '{"action":"supersede_a","merged_content":"","reasoning":"b newer"}'
    consolidator = MemoryConsolidator(store, MockClient(response))
    entry_a = make_entry()
    entry_b = make_entry()
    decision = consolidator.consolidate_pair(entry_a, entry_b)
    assert decision.action == "supersede_a"


def test_consolidate_supersede_b(store):
    response = '{"action":"supersede_b","merged_content":"","reasoning":"a newer"}'
    consolidator = MemoryConsolidator(store, MockClient(response))
    entry_a = make_entry()
    entry_b = make_entry()
    decision = consolidator.consolidate_pair(entry_a, entry_b)
    assert decision.action == "supersede_b"


def test_consolidate_parse_error(store):
    consolidator = MemoryConsolidator(store, MockClient("not json at all"))
    entry_a = make_entry()
    entry_b = make_entry()
    # Should not raise; falls back to keep_both
    decision = consolidator.consolidate_pair(entry_a, entry_b)
    assert decision.action == "keep_both"


def test_consolidate_invalid_action(store):
    response = '{"action":"invalid","merged_content":"","reasoning":""}'
    consolidator = MemoryConsolidator(store, MockClient(response))
    entry_a = make_entry()
    entry_b = make_entry()
    decision = consolidator.consolidate_pair(entry_a, entry_b)
    assert decision.action == "keep_both"


# ---------------------------------------------------------------------------
# find_candidates tests
# ---------------------------------------------------------------------------

def test_find_candidates_similar(store):
    # English content so word-level Jaccard tokenisation yields overlap >= 0.55
    content_a = "using sqlite as local database storage for the application"
    content_b = "sqlite is used as local database storage in the application"
    entry_a = make_entry(content=content_a)
    entry_b = make_entry(content=content_b)
    store.add(entry_a)
    store.add(entry_b)
    consolidator = MemoryConsolidator(store, MockClient("{}"))
    pairs = consolidator.find_candidates("u1")
    assert len(pairs) >= 1
    ids_in_pairs = {e.id for pair in pairs for e in pair}
    assert entry_a.id in ids_in_pairs
    assert entry_b.id in ids_in_pairs


def test_find_candidates_different(store):
    entry_a = make_entry(content="Python is a programming language used for scripting")
    entry_b = make_entry(content="The weather today is sunny and warm outside")
    store.add(entry_a)
    store.add(entry_b)
    consolidator = MemoryConsolidator(store, MockClient("{}"))
    pairs = consolidator.find_candidates("u1")
    assert pairs == []


def test_find_candidates_same_kind_only(store):
    # Same text content but different kinds — should NOT be paired
    shared_content = "使用 SQLite 作为本地数据库存储方案"
    entry_semantic = make_entry(kind="semantic", content=shared_content)
    entry_policy = make_entry(kind="policy", content=shared_content)
    store.add(entry_semantic)
    store.add(entry_policy)
    consolidator = MemoryConsolidator(store, MockClient("{}"))
    pairs = consolidator.find_candidates("u1")
    # Cross-kind pair must not appear
    for ea, eb in pairs:
        assert ea.kind == eb.kind


# ---------------------------------------------------------------------------
# run() integration tests
# ---------------------------------------------------------------------------

def test_run_returns_result(store):
    consolidator = MemoryConsolidator(store, MockClient('{"action":"keep_both","merged_content":"","reasoning":""}'))
    result = consolidator.run("u1")
    assert isinstance(result, ConsolidationResult)


def test_run_processed_pairs(store):
    consolidator = MemoryConsolidator(store, MockClient('{"action":"keep_both","merged_content":"","reasoning":""}'))
    result = consolidator.run("u1")
    assert result.processed_pairs >= 0


def test_run_merge_creates_entry(store):
    content_a = "using sqlite as local database storage for the application"
    content_b = "sqlite is used as local database storage in the application"
    entry_a = make_entry(content=content_a)
    entry_b = make_entry(content=content_b)
    store.add(entry_a)
    store.add(entry_b)
    response = '{"action":"merge","merged_content":"sqlite is used as local database storage","reasoning":"duplicate"}'
    consolidator = MemoryConsolidator(store, MockClient(response))
    result = consolidator.run("u1")
    assert len(result.entries_created) > 0


def test_run_supersede_deletes_entry(store):
    content_a = "using sqlite as local database storage for the application"
    content_b = "sqlite is used as local database storage in the application"
    entry_a = make_entry(content=content_a)
    entry_b = make_entry(content=content_b)
    store.add(entry_a)
    store.add(entry_b)
    response = '{"action":"supersede_a","merged_content":"","reasoning":"b is newer"}'
    consolidator = MemoryConsolidator(store, MockClient(response))
    result = consolidator.run("u1")
    assert len(result.entries_superseded) > 0


# ---------------------------------------------------------------------------
# create_model_client factory tests
# ---------------------------------------------------------------------------

def test_factory_ollama():
    client = create_model_client({"type": "ollama"})
    assert isinstance(client, OllamaClient)


def test_factory_vllm():
    client = create_model_client({"type": "vllm", "model": "m"})
    assert isinstance(client, VLLMClient)


def test_factory_unknown():
    with pytest.raises(ValueError):
        create_model_client({"type": "xyz"})
