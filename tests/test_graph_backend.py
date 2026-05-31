import sys
sys.path.insert(0, '/mnt/e/ai记忆系统/memory-core')
import pytest
from app.memory.schema import MemoryEntry
from app.memory.graph_backend import (
    GraphNode, GraphEdge, GraphQueryResult,
    GraphBackend, NullGraphBackend, create_graph_backend,
)


def make_entry(**kwargs):
    defaults = dict(user_id="u1", kind="semantic", content="test graph content", source_type="test")
    defaults.update(kwargs)
    return MemoryEntry.create(**defaults)


@pytest.fixture
def graph():
    return NullGraphBackend()


def test_add_node_returns_graph_node(graph):
    entry = make_entry()
    node = graph.add_node(entry)
    assert isinstance(node, GraphNode)
    assert node.memory_id == entry.id


def test_add_node_label_is_kind(graph):
    entry = make_entry(kind="episodic")
    node = graph.add_node(entry)
    assert node.label == entry.kind


def test_get_node_after_add(graph):
    entry = make_entry()
    graph.add_node(entry)
    retrieved = graph.get_node(entry.id)
    assert retrieved is not None
    assert retrieved.memory_id == entry.id


def test_get_node_missing(graph):
    result = graph.get_node("nonexistent")
    assert result is None


def test_add_edge_returns_graph_edge(graph):
    entry_a = make_entry()
    entry_b = make_entry()
    graph.add_node(entry_a)
    graph.add_node(entry_b)
    edge = graph.add_edge(entry_a.id, entry_b.id, "related_to")
    assert isinstance(edge, GraphEdge)


def test_add_edge_ids(graph):
    entry_a = make_entry()
    entry_b = make_entry()
    graph.add_node(entry_a)
    graph.add_node(entry_b)
    edge = graph.add_edge(entry_a.id, entry_b.id, "related_to")
    assert edge.source_id == entry_a.id
    assert edge.target_id == entry_b.id


def test_get_neighbors_direct(graph):
    entry_a = make_entry()
    entry_b = make_entry()
    graph.add_node(entry_a)
    graph.add_node(entry_b)
    graph.add_edge(entry_a.id, entry_b.id, "related_to")
    neighbors = graph.get_neighbors(entry_a.id, depth=1)
    assert entry_b.id in neighbors


def test_get_neighbors_empty(graph):
    neighbors = graph.get_neighbors("no_node", depth=1)
    assert neighbors == []


def test_get_neighbors_with_filter(graph):
    entry_a = make_entry()
    entry_b = make_entry()
    entry_c = make_entry()
    graph.add_node(entry_a)
    graph.add_node(entry_b)
    graph.add_node(entry_c)
    graph.add_edge(entry_a.id, entry_b.id, "derived_from")
    graph.add_edge(entry_a.id, entry_c.id, "related_to")
    neighbors = graph.get_neighbors(entry_a.id, relation_filter="derived_from")
    assert entry_b.id in neighbors
    assert entry_c.id not in neighbors


def test_delete_node(graph):
    entry_a = make_entry()
    graph.add_node(entry_a)
    graph.delete_node(entry_a.id)
    assert graph.get_node(entry_a.id) is None


def test_delete_node_removes_edges(graph):
    entry_a = make_entry()
    entry_b = make_entry()
    graph.add_node(entry_a)
    graph.add_node(entry_b)
    graph.add_edge(entry_a.id, entry_b.id, "related_to")
    graph.delete_node(entry_a.id)
    neighbors = graph.get_neighbors(entry_b.id)
    assert entry_a.id not in neighbors


def test_search_graph_returns_result(graph):
    for _ in range(3):
        graph.add_node(make_entry())
    result = graph.search_graph("semantic")
    assert isinstance(result, GraphQueryResult)


def test_search_graph_result_type(graph):
    for _ in range(3):
        graph.add_node(make_entry())
    result = graph.search_graph("semantic")
    assert isinstance(result.memory_ids, list)


def test_create_graph_backend_null():
    backend = create_graph_backend("null")
    assert isinstance(backend, NullGraphBackend)


def test_create_graph_backend_unknown():
    with pytest.raises(NotImplementedError):
        create_graph_backend("graphiti")
