from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

from app.memory.schema import MemoryEntry


@dataclass
class GraphNode:
    node_id: str
    memory_id: str
    label: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge:
    edge_id: str
    source_id: str
    target_id: str
    relation: str
    weight: float = 1.0


@dataclass
class GraphQueryResult:
    node_ids: list[str]
    memory_ids: list[str]
    scores: dict[str, float] = field(default_factory=dict)


class GraphBackend(abc.ABC):
    @abc.abstractmethod
    def add_node(self, memory: MemoryEntry) -> GraphNode:
        """Create/upsert a graph node from a MemoryEntry."""
        ...

    @abc.abstractmethod
    def add_edge(
        self,
        source_memory_id: str,
        target_memory_id: str,
        relation: str,
        weight: float = 1.0,
    ) -> GraphEdge:
        ...

    @abc.abstractmethod
    def delete_node(self, memory_id: str) -> None:
        ...

    @abc.abstractmethod
    def get_neighbors(
        self,
        memory_id: str,
        depth: int = 1,
        relation_filter: str | None = None,
    ) -> list[str]:
        """Return list of memory_ids of neighbors."""
        ...

    @abc.abstractmethod
    def search_graph(self, query: str, top_k: int = 5) -> GraphQueryResult:
        ...

    @abc.abstractmethod
    def get_node(self, memory_id: str) -> GraphNode | None:
        ...


class NullGraphBackend(GraphBackend):
    """In-memory dict-based implementation for testing and as a safe default."""

    def __init__(self) -> None:
        self._nodes: dict[str, GraphNode] = {}
        self._edges: list[GraphEdge] = []

    def add_node(self, memory: MemoryEntry) -> GraphNode:
        node = GraphNode(
            node_id=memory.id,
            memory_id=memory.id,
            label=memory.kind,
            properties={
                "status": memory.status,
                "temperature": memory.temperature,
            },
        )
        self._nodes[memory.id] = node
        return node

    def add_edge(
        self,
        source_memory_id: str,
        target_memory_id: str,
        relation: str,
        weight: float = 1.0,
    ) -> GraphEdge:
        edge = GraphEdge(
            edge_id=f"{source_memory_id}-{target_memory_id}-{relation}",
            source_id=source_memory_id,
            target_id=target_memory_id,
            relation=relation,
            weight=weight,
        )
        self._edges.append(edge)
        return edge

    def delete_node(self, memory_id: str) -> None:
        self._nodes.pop(memory_id, None)
        self._edges = [
            e
            for e in self._edges
            if e.source_id != memory_id and e.target_id != memory_id
        ]

    def get_neighbors(
        self,
        memory_id: str,
        depth: int = 1,
        relation_filter: str | None = None,
    ) -> list[str]:
        visited: set[str] = {memory_id}
        frontier: set[str] = {memory_id}

        for _ in range(max(depth, 0)):
            next_frontier: set[str] = set()
            for mid in frontier:
                for edge in self._edges:
                    if relation_filter and edge.relation != relation_filter:
                        continue
                    if edge.source_id == mid and edge.target_id not in visited:
                        next_frontier.add(edge.target_id)
                    elif edge.target_id == mid and edge.source_id not in visited:
                        next_frontier.add(edge.source_id)
            visited.update(next_frontier)
            frontier = next_frontier
            if len(visited) >= 100:
                break

        visited.discard(memory_id)
        return list(visited)[:100]

    def search_graph(self, query: str, top_k: int = 5) -> GraphQueryResult:
        query_lower = query.lower()
        matches: list[tuple[str, float]] = []

        for memory_id, node in self._nodes.items():
            score = 0.0
            if query_lower in node.label.lower():
                score += 1.0
            for v in node.properties.values():
                if query_lower in str(v).lower():
                    score += 0.5
            if score > 0.0:
                matches.append((memory_id, score))

        matches.sort(key=lambda x: x[1], reverse=True)
        top = matches[:top_k]

        node_ids = [mid for mid, _ in top]
        memory_ids = node_ids[:]
        scores = {mid: s for mid, s in top}
        return GraphQueryResult(node_ids=node_ids, memory_ids=memory_ids, scores=scores)

    def get_node(self, memory_id: str) -> GraphNode | None:
        return self._nodes.get(memory_id)


def create_graph_backend(backend_type: str = "null", **kwargs: Any) -> GraphBackend:
    if backend_type == "null":
        return NullGraphBackend()
    raise NotImplementedError(
        f"Graph backend '{backend_type}' not yet implemented. Available: null"
    )
