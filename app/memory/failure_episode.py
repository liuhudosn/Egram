from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.memory.schema import MemoryEntry
from app.memory.store import MemoryStore
from app.memory.retrieval import MemoryRetriever

__all__ = [
    "FailureEpisodeData",
    "format_failure_content",
    "parse_failure_content",
    "record_failure",
    "recall_failures",
    "summarize_failure",
]

_LABEL_TASK = "任务"
_LABEL_ATTEMPT = "尝试"
_LABEL_FAILURE_REASON = "失败原因"
_LABEL_SOLUTION = "最终解决"
_LABEL_AVOID_NEXT = "下次避免"
_LABEL_RELATED_FILES = "关联文件"
_LABEL_RELATED_COMMANDS = "关联命令"

_LABEL_TO_KEY: dict[str, str] = {
    _LABEL_TASK: "task",
    _LABEL_ATTEMPT: "attempt",
    _LABEL_FAILURE_REASON: "failure_reason",
    _LABEL_SOLUTION: "solution",
    _LABEL_AVOID_NEXT: "avoid_next",
    _LABEL_RELATED_FILES: "related_files",
    _LABEL_RELATED_COMMANDS: "related_commands",
}


@dataclass
class FailureEpisodeData:
    task: str
    attempt: str
    failure_reason: str
    solution: str
    avoid_next: str
    related_files: list[str] = field(default_factory=list)
    related_commands: list[str] = field(default_factory=list)


def format_failure_content(data: FailureEpisodeData) -> str:
    related_files_str = ", ".join(data.related_files)
    related_commands_str = ", ".join(data.related_commands)
    lines = [
        f"{_LABEL_TASK}：{data.task}",
        f"{_LABEL_ATTEMPT}：{data.attempt}",
        f"{_LABEL_FAILURE_REASON}：{data.failure_reason}",
        f"{_LABEL_SOLUTION}：{data.solution}",
        f"{_LABEL_AVOID_NEXT}：{data.avoid_next}",
        f"{_LABEL_RELATED_FILES}：{related_files_str}",
        f"{_LABEL_RELATED_COMMANDS}：{related_commands_str}",
    ]
    return "\n".join(lines)


def parse_failure_content(content: str) -> dict[str, str]:
    result: dict[str, str] = {
        "task": "",
        "attempt": "",
        "failure_reason": "",
        "solution": "",
        "avoid_next": "",
        "related_files": "",
        "related_commands": "",
    }
    for line in content.splitlines():
        for label, key in _LABEL_TO_KEY.items():
            prefix = f"{label}："
            if line.startswith(prefix):
                result[key] = line[len(prefix):]
                break
    return result


def record_failure(
    store: MemoryStore,
    data: FailureEpisodeData,
    user_id: str,
    project_id: str | None = None,
    confidence: float = 0.85,
    source_type: str = "failure_record",
    actor: str = "system",
) -> MemoryEntry:
    content = format_failure_content(data)
    entry = MemoryEntry.create(
        user_id=user_id,
        kind="failure_episode",
        content=content,
        source_type=source_type,
        project_id=project_id,
        temperature="warm",
        confidence=confidence,
    )
    return store.add(entry)


def recall_failures(
    retriever: MemoryRetriever,
    task_description: str,
    user_id: str,
    project_id: str | None = None,
    top_k: int = 5,
) -> list[MemoryEntry]:
    result = retriever.retrieve(
        task_description,
        user_id,
        project_id=project_id,
        kinds=["failure_episode"],
        top_k=top_k,
    )
    return result.entries


def summarize_failure(entry: MemoryEntry) -> dict[str, str]:
    return parse_failure_content(entry.content)
