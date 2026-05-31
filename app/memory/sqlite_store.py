from __future__ import annotations

import json
import sqlite3
import sys
import os
from datetime import datetime
from typing import Any

# Ensure project root is on the path when running this module directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from app.memory.schema import MemoryEntry, MemoryEvent
from app.memory.store import MemoryStore

_UPDATABLE_FIELDS = {
    "kind",
    "temperature",
    "content",
    "summary",
    "source_type",
    "source_id",
    "derived_from",
    "confidence",
    "status",
    "embedding_model",
    "embedding_version",
    "cache_friendly",
    "last_accessed_at",
    "access_count",
    "project_id",
}


class SQLiteMemoryStore(MemoryStore):
    """Concrete MemoryStore backed by a local SQLite database."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        # For :memory: databases every sqlite3.connect() call would create a
        # fresh, empty database.  Keep a single persistent connection so that
        # the schema initialised here survives across method calls.
        self._persistent_conn: sqlite3.Connection | None = None
        if db_path == ":memory:":
            self._persistent_conn = self._make_conn()
        with self._connect() as conn:
            self._init_db(conn)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.execute("PRAGMA foreign_keys=ON")
        conn.row_factory = sqlite3.Row
        return conn

    def _connect(self) -> sqlite3.Connection:
        if self._persistent_conn is not None:
            return self._persistent_conn
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys=ON")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                project_id TEXT,
                kind TEXT NOT NULL,
                temperature TEXT NOT NULL DEFAULT 'warm',
                content TEXT NOT NULL,
                summary TEXT,
                source_type TEXT NOT NULL,
                source_id TEXT,
                derived_from TEXT NOT NULL DEFAULT '[]',
                confidence REAL NOT NULL DEFAULT 0.7,
                status TEXT NOT NULL DEFAULT 'active',
                embedding_model TEXT,
                embedding_version TEXT,
                cache_friendly INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_accessed_at TEXT,
                access_count INTEGER NOT NULL DEFAULT 0
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
                USING fts5(content, summary, content='memories', content_rowid='rowid');

            CREATE TABLE IF NOT EXISTS memory_events (
                id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                actor TEXT NOT NULL,
                payload TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );
            """
        )
        conn.commit()

    def _row_to_entry(self, row: sqlite3.Row) -> MemoryEntry:
        data = dict(row)
        data["derived_from"] = json.loads(data["derived_from"] or "[]")
        data["cache_friendly"] = bool(data["cache_friendly"])
        for dt_field in ("created_at", "updated_at", "last_accessed_at"):
            if data.get(dt_field):
                data[dt_field] = datetime.fromisoformat(data[dt_field])
        return MemoryEntry(**data)

    def _row_to_event(self, row: sqlite3.Row) -> MemoryEvent:
        data = dict(row)
        data["payload"] = json.loads(data["payload"] or "{}")
        data["created_at"] = datetime.fromisoformat(data["created_at"])
        return MemoryEvent(**data)

    def _write_event(
        self,
        conn: sqlite3.Connection,
        memory_id: str,
        event_type: str,
        actor: str,
        payload: dict[str, Any],
    ) -> None:
        event = MemoryEvent.create(
            memory_id=memory_id,
            event_type=event_type,
            actor=actor,
            payload=payload,
        )
        conn.execute(
            "INSERT INTO memory_events (id, memory_id, event_type, actor, payload, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                event.id,
                event.memory_id,
                event.event_type,
                event.actor,
                json.dumps(event.payload),
                event.created_at.isoformat(),
            ),
        )

    def _mark_deleted(
        self,
        conn: sqlite3.Connection,
        memory_id: str,
        actor: str,
    ) -> None:
        now = datetime.utcnow().isoformat()
        conn.execute(
            "UPDATE memories SET status='deleted', updated_at=? WHERE id=?",
            (now, memory_id),
        )
        self._write_event(conn, memory_id, "delete", actor, {})

    # ------------------------------------------------------------------
    # MemoryStore interface
    # ------------------------------------------------------------------

    def add(self, entry: MemoryEntry) -> MemoryEntry:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memories
                    (id, user_id, project_id, kind, temperature, content, summary,
                     source_type, source_id, derived_from, confidence, status,
                     embedding_model, embedding_version, cache_friendly,
                     created_at, updated_at, last_accessed_at, access_count)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    entry.id,
                    entry.user_id,
                    entry.project_id,
                    entry.kind,
                    entry.temperature,
                    entry.content,
                    entry.summary,
                    entry.source_type,
                    entry.source_id,
                    json.dumps(entry.derived_from),
                    entry.confidence,
                    entry.status,
                    entry.embedding_model,
                    entry.embedding_version,
                    int(entry.cache_friendly),
                    entry.created_at.isoformat(),
                    entry.updated_at.isoformat(),
                    entry.last_accessed_at.isoformat() if entry.last_accessed_at else None,
                    entry.access_count,
                ),
            )
            # Keep FTS index in sync
            conn.execute(
                "INSERT INTO memories_fts(rowid, content, summary) "
                "SELECT rowid, content, summary FROM memories WHERE id=?",
                (entry.id,),
            )
            self._write_event(conn, entry.id, "create", "system", {})
            conn.commit()
        return entry

    def get(self, memory_id: str) -> MemoryEntry | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM memories WHERE id=?", (memory_id,)
            ).fetchone()
        if row is None:
            return None
        return self._row_to_entry(row)

    def update(self, memory_id: str, actor: str = "system", **kwargs: Any) -> MemoryEntry:
        allowed = {k: v for k, v in kwargs.items() if k in _UPDATABLE_FIELDS}
        if not allowed:
            entry = self.get(memory_id)
            if entry is None:
                raise KeyError(f"Memory not found: {memory_id}")
            return entry

        now = datetime.utcnow().isoformat()
        set_clauses = ", ".join(f"{k}=?" for k in allowed)
        values: list[Any] = []
        for k, v in allowed.items():
            if k == "derived_from":
                values.append(json.dumps(v))
            elif k == "cache_friendly":
                values.append(int(v))
            elif isinstance(v, datetime):
                values.append(v.isoformat())
            else:
                values.append(v)

        with self._connect() as conn:
            conn.execute(
                f"UPDATE memories SET {set_clauses}, updated_at=? WHERE id=?",
                (*values, now, memory_id),
            )
            # Refresh FTS if content or summary changed
            if "content" in allowed or "summary" in allowed:
                row = conn.execute(
                    "SELECT rowid, content, summary FROM memories WHERE id=?",
                    (memory_id,),
                ).fetchone()
                if row:
                    conn.execute(
                        "INSERT INTO memories_fts(memories_fts, rowid, content, summary) "
                        "VALUES('delete', ?, ?, ?)",
                        (row["rowid"], row["content"], row["summary"]),
                    )
                    conn.execute(
                        "INSERT INTO memories_fts(rowid, content, summary) "
                        "VALUES(?, ?, ?)",
                        (row["rowid"], row["content"], row["summary"]),
                    )
            self._write_event(conn, memory_id, "update", actor, allowed)
            conn.commit()

        entry = self.get(memory_id)
        if entry is None:
            raise KeyError(f"Memory not found after update: {memory_id}")
        return entry

    def delete(
        self, memory_id: str, cascade: bool = True, actor: str = "system"
    ) -> list[str]:
        deleted: list[str] = []
        to_process = [memory_id]

        with self._connect() as conn:
            while to_process:
                current_id = to_process.pop()
                # Skip if already deleted in this operation
                if current_id in deleted:
                    continue
                row = conn.execute(
                    "SELECT status FROM memories WHERE id=?", (current_id,)
                ).fetchone()
                if row is None or row["status"] == "deleted":
                    continue

                self._mark_deleted(conn, current_id, actor)
                deleted.append(current_id)

                if cascade:
                    # Find memories that derive from current_id
                    derived_rows = conn.execute(
                        "SELECT id FROM memories WHERE derived_from LIKE ? AND status='active'",
                        (f"%{current_id}%",),
                    ).fetchall()
                    for dr in derived_rows:
                        candidate = dr["id"]
                        if candidate not in deleted:
                            # Verify the ID is actually in the derived_from list
                            full_row = conn.execute(
                                "SELECT derived_from FROM memories WHERE id=?", (candidate,)
                            ).fetchone()
                            if full_row:
                                derived_list = json.loads(full_row["derived_from"] or "[]")
                                if current_id in derived_list:
                                    to_process.append(candidate)

            conn.commit()

        return deleted

    def search(
        self,
        query: str,
        user_id: str,
        project_id: str | None = None,
        kinds: list[str] | None = None,
        top_k: int = 10,
    ) -> list[MemoryEntry]:
        sql = (
            "SELECT m.* FROM memories_fts fts "
            "JOIN memories m ON fts.rowid = m.rowid "
            "WHERE fts.memories_fts MATCH ? "
            "AND m.user_id = ? "
            "AND m.status = 'active'"
        )
        params: list[Any] = [query, user_id]

        if project_id is not None:
            sql += " AND m.project_id = ?"
            params.append(project_id)

        if kinds:
            placeholders = ",".join("?" * len(kinds))
            sql += f" AND m.kind IN ({placeholders})"
            params.extend(kinds)

        sql += " LIMIT ?"
        params.append(top_k)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        return [self._row_to_entry(r) for r in rows]

    def list_all(
        self,
        user_id: str,
        project_id: str | None = None,
        top_k: int = 10000,
    ) -> list[MemoryEntry]:
        """Return all active entries for a user/project via direct SQL (no FTS)."""
        sql = (
            "SELECT * FROM memories WHERE user_id=? AND status='active'"
        )
        params: list[Any] = [user_id]
        if project_id is not None:
            sql += " AND project_id=?"
            params.append(project_id)
        sql += " LIMIT ?"
        params.append(top_k)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def list_events(self, memory_id: str) -> list[MemoryEvent]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM memory_events WHERE memory_id=? ORDER BY created_at ASC",
                (memory_id,),
            ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def get_derived(self, memory_id: str) -> list[MemoryEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM memories WHERE derived_from LIKE ? AND status='active'",
                (f"%{memory_id}%",),
            ).fetchall()

        results: list[MemoryEntry] = []
        for row in rows:
            entry = self._row_to_entry(row)
            if memory_id in entry.derived_from:
                results.append(entry)
        return results
