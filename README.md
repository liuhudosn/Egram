<div align="center">

# Engram

### Local-first memory infrastructure for AI agents.

**Structured. Traceable. Deletable. Searchable. MCP-ready.**

Engram is a local-first AI memory core for agents and MCP clients. It provides structured, traceable, deletable, searchable long-term memory with SQLite storage, FTS retrieval, hot-memory injection, failure episodes, audit hooks, and pluggable vector/graph backends.

</div>

---

## Why Engram?

Most AI memory tools are either **vector-first**, **cloud-first**, or **framework-bound**. Engram is designed as a compact memory core that agents can actually own, inspect, delete, audit, and reuse across tools.

```text
AI Agents / MCP Clients
        │
        ▼
┌───────────────────────────┐
│          Engram           │
│  Local AI Memory Core     │
├───────────────────────────┤
│ Schema  │ Store │ Search  │
│ Trace   │ Audit │ Inject  │
│ Failure │ Cost  │ Graph*  │
└───────────────────────────┘
        │
        ▼
 SQLite / FTS / Vector* / Graph*

* pluggable extension points
```

---

## Core Advantages

| Engram advantage | Why it matters |
|---|---|
| **Local-first by default** | Keep agent memory under your control instead of locking it in a remote service. |
| **Structured memory schema** | Store semantic, episodic, procedural, policy, preference, decision, and failure memories intentionally. |
| **Traceable provenance** | Use `derived_from` and event logs to understand where a memory came from. |
| **Deletable memory graph** | Cascade deletion prevents stale derived memories from surviving after their source is removed. |
| **FTS search today, hybrid tomorrow** | SQLite FTS works now; vector and graph backends are designed as extension points. |
| **Hot-memory injection** | Stable prompt-cache-friendly memory blocks for policies, preferences, and decisions. |
| **Failure episodes** | Capture mistakes, fixes, and “next time avoid” lessons so agents improve over time. |
| **Audit hooks** | Detect duplicate, conflicting, stale, quarantined, and low-confidence memories. |
| **MCP-ready** | Exposes memory tools for compatible agent clients through a minimal MCP server. |

---

## Features

- Local-first SQLite memory store with FTS search
- Structured memory schema with semantic, episodic, procedural, policy, preference, decision, and failure episode kinds
- Provenance via `derived_from` and cascade deletion
- Hot memory injection for prompt-cache-friendly context
- Failure episode helpers for learning from mistakes
- Memory audit hooks for duplicate, conflict, stale, quarantine, and confidence checks
- Minimal MCP server exposing `memory.search`, `memory.write`, `memory.delete`, and `memory.audit`
- Pluggable embedding, consolidation, and graph backend interfaces

---

## Memory Types

```text
semantic         durable facts and concepts
 episodic        past tasks, events, attempts, outcomes
 procedural      how-to steps and repeatable workflows
 policy          project or system rules
 preference      user or team preferences
 decision        architecture and implementation decisions
 failure_episode mistakes, fixes, and prevention notes
```

---

## MCP Tools

Engram exposes four minimal memory tools:

```text
memory.search   recall relevant memories
memory.write    store structured long-term memory
memory.delete   delete memory with optional cascade
memory.audit    inspect memory quality and risk
```

---

## Quick Start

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

---

## Configuration

Engram stores memory in `~/.engram/memories.db` by default.

Override it with:

```bash
export ENGRAM_DB_PATH=/path/to/memories.db
```

`MEMORY_CORE_DB_PATH` is still accepted as a backward-compatible fallback.

---

## Design Philosophy

Engram is not trying to be a giant knowledge platform. It is a focused memory core for agentic workflows:

```text
small core
+ clear schema
+ local storage
+ deletion and provenance
+ MCP interoperability
+ future vector / graph expansion
```

The goal is simple:

> Give AI agents memory that is useful, inspectable, controllable, and safe to evolve.

