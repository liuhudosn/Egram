from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = ["MemoryEntry", "MemoryEvent"]


class MemoryEntry(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: str
    project_id: str | None = None
    kind: Literal["semantic", "episodic", "procedural", "policy", "preference", "decision", "failure_episode"]
    temperature: Literal["hot", "warm", "cold"] = "warm"
    content: str
    summary: str | None = None
    source_type: str
    source_id: str | None = None
    derived_from: list[str] = Field(default_factory=list)
    confidence: float = 0.7
    status: Literal["active", "quarantine", "deleted"] = "active"
    embedding_model: str | None = None
    embedding_version: str | None = None
    cache_friendly: bool = False
    created_at: datetime
    updated_at: datetime
    last_accessed_at: datetime | None = None
    access_count: int = 0

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"confidence must be between 0.0 and 1.0, got {v}")
        return v

    @classmethod
    def create(
        cls,
        *,
        user_id: str,
        kind: str,
        content: str,
        source_type: str,
        **kwargs: Any,
    ) -> "MemoryEntry":
        now = datetime.utcnow()
        return cls(
            id="mem_" + str(uuid.uuid4()),
            user_id=user_id,
            kind=kind,
            content=content,
            source_type=source_type,
            created_at=now,
            updated_at=now,
            **kwargs,
        )


class MemoryEvent(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    memory_id: str
    event_type: Literal["create", "update", "delete", "access", "supersede"]
    actor: str
    payload: dict[str, Any]
    created_at: datetime

    @classmethod
    def create(
        cls,
        *,
        memory_id: str,
        event_type: str,
        actor: str,
        payload: dict[str, Any],
    ) -> "MemoryEvent":
        return cls(
            id="evt_" + str(uuid.uuid4()),
            memory_id=memory_id,
            event_type=event_type,
            actor=actor,
            payload=payload,
            created_at=datetime.utcnow(),
        )
