# Engram

Engram is a local-first AI memory core for agents and MCP clients. It provides structured, traceable, deletable, searchable long-term memory with SQLite storage, FTS retrieval, hot-memory injection, failure episodes, audit hooks, and pluggable vector/graph backends.

## Features

- Local-first SQLite memory store with FTS search
- Structured memory schema with semantic, episodic, procedural, policy, preference, decision, and failure episode kinds
- Provenance via `derived_from` and cascade deletion
- Hot memory injection for prompt-cache-friendly context
- Failure episode helpers for learning from mistakes
- Memory audit hooks for duplicate, conflict, stale, quarantine, and confidence checks
- Minimal MCP server exposing `memory.search`, `memory.write`, `memory.delete`, and `memory.audit`
- Pluggable embedding, consolidation, and graph backend interfaces

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .[test]
pytest -q
```

Run the MCP server:

```bash
./run-mcp.sh
# or
engram-mcp
```

## Configuration

Engram stores memory in `~/.engram/memories.db` by default. Override it with:

```bash
export ENGRAM_DB_PATH=/path/to/memories.db
```

`MEMORY_CORE_DB_PATH` is still accepted as a backward-compatible fallback.
