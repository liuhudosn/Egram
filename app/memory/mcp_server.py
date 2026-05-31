from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from app.memory.schema import MemoryEntry
from app.memory.sqlite_store import SQLiteMemoryStore
from app.memory.retrieval import MemoryRetriever
from app.memory.audit import MemoryAuditor

DB_PATH = os.environ.get(
    "ENGRAM_DB_PATH",
    os.environ.get(
        "MEMORY_CORE_DB_PATH",
        str(Path.home() / ".engram" / "memories.db"),
    ),
)

VALID_KINDS = {
    "semantic",
    "episodic",
    "procedural",
    "policy",
    "preference",
    "decision",
    "failure_episode",
}

_store: SQLiteMemoryStore | None = None


def get_store() -> SQLiteMemoryStore:
    global _store
    if _store is None:
        db_dir = Path(DB_PATH).parent
        db_dir.mkdir(parents=True, exist_ok=True)
        _store = SQLiteMemoryStore(DB_PATH)
    return _store


def _handle_search(
    store: SQLiteMemoryStore,
    query: str,
    user_id: str,
    project_id: str | None,
    kinds: list[str] | None,
    top_k: int,
) -> str:
    try:
        retriever = MemoryRetriever(store)
        result = retriever.retrieve(
            query,
            user_id=user_id,
            project_id=project_id,
            kinds=kinds,
            top_k=top_k,
        )
        entries = [
            {
                "id": e.id,
                "kind": e.kind,
                "temperature": e.temperature,
                "content": e.content[:300],
                "confidence": e.confidence,
                "status": e.status,
                "created_at": e.created_at.isoformat() if e.created_at else None,
            }
            for e in result.entries
        ]
        return json.dumps(entries)
    except Exception as e:
        return json.dumps({"error": str(e)})


def _handle_write(
    store: SQLiteMemoryStore,
    kind: str,
    content: str,
    user_id: str,
    project_id: str | None,
    source_type: str,
    confidence: float,
    cache_friendly: bool,
    temperature: str,
    summary: str | None,
) -> str:
    try:
        if kind not in VALID_KINDS:
            return json.dumps(
                {"error": f"Invalid kind '{kind}'. Must be one of: {sorted(VALID_KINDS)}"}
            )
        entry = MemoryEntry.create(
            user_id=user_id,
            kind=kind,
            content=content,
            source_type=source_type,
            project_id=project_id,
            confidence=confidence,
            cache_friendly=cache_friendly,
            temperature=temperature,
            summary=summary,
        )
        saved = store.add(entry)
        return json.dumps(
            {
                "id": saved.id,
                "kind": saved.kind,
                "content": saved.content[:300],
                "created_at": saved.created_at.isoformat() if saved.created_at else None,
            }
        )
    except Exception as e:
        return json.dumps({"error": str(e)})


def _handle_delete(
    store: SQLiteMemoryStore,
    memory_id: str,
    cascade: bool,
    actor: str,
) -> str:
    try:
        deleted_ids = store.delete(memory_id, cascade=cascade, actor=actor)
        return json.dumps({"deleted_ids": deleted_ids, "count": len(deleted_ids)})
    except Exception as e:
        return json.dumps({"error": str(e)})


def _handle_audit(
    store: SQLiteMemoryStore,
    user_id: str,
    project_id: str | None,
    checks: list[str] | None,
) -> str:
    try:
        auditor = MemoryAuditor(store)
        report = auditor.audit(user_id=user_id, project_id=project_id, checks=checks)
        issues = [
            {
                "check": issue.check,
                "severity": issue.severity,
                "memory_ids": issue.memory_ids,
                "description": issue.description,
            }
            for issue in report.issues
        ]
        return json.dumps(
            {
                "checks_run": report.checks_run,
                "issue_count": len(report.issues),
                "issues": issues,
            }
        )
    except Exception as e:
        return json.dumps({"error": str(e)})


mcp = FastMCP("Engram", instructions="Engram AI Memory Core MCP Server")


@mcp.tool(name="memory.search")
def tool_search(
    query: str,
    user_id: str = "default",
    project_id: str | None = None,
    kinds: list[str] | None = None,
    top_k: int = 5,
) -> str:
    return _handle_search(get_store(), query, user_id, project_id, kinds, top_k)


@mcp.tool(name="memory.write")
def tool_write(
    kind: str,
    content: str,
    user_id: str = "default",
    project_id: str | None = None,
    source_type: str = "mcp",
    confidence: float = 0.7,
    cache_friendly: bool = False,
    temperature: str = "warm",
    summary: str | None = None,
) -> str:
    return _handle_write(
        get_store(),
        kind,
        content,
        user_id,
        project_id,
        source_type,
        confidence,
        cache_friendly,
        temperature,
        summary,
    )


@mcp.tool(name="memory.delete")
def tool_delete(
    memory_id: str,
    cascade: bool = True,
    actor: str = "mcp",
) -> str:
    return _handle_delete(get_store(), memory_id, cascade, actor)


@mcp.tool(name="memory.audit")
def tool_audit(
    user_id: str = "default",
    project_id: str | None = None,
    checks: list[str] | None = None,
) -> str:
    return _handle_audit(get_store(), user_id, project_id, checks)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
