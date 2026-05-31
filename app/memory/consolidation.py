"""Small-model consolidation pipeline for the AI Memory System.

Supports Ollama, vLLM, and any OpenAI-compatible API as the small model backend.
Uses stdlib urllib.request only — no external HTTP dependencies.
"""
from __future__ import annotations

import abc
import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Literal

from app.memory.audit import _jaccard, _tokenize
from app.memory.schema import MemoryEntry
from app.memory.store import MemoryStore


# ---------------------------------------------------------------------------
# HTTP helper
# ---------------------------------------------------------------------------

def _post_json(
    url: str,
    payload: dict,
    headers: dict | None = None,
    timeout: float = 30.0,
) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if headers:
        for k, v in headers.items():
            req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ConsolidationError(Exception):
    """Raised when a small-model backend call fails."""


# ---------------------------------------------------------------------------
# Abstract client interface
# ---------------------------------------------------------------------------

class SmallModelClient(abc.ABC):
    @abc.abstractmethod
    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
    ) -> str:
        """Send messages and return the assistant reply text.

        Raises ConsolidationError on any transport or API failure.
        """

    @property
    @abc.abstractmethod
    def model_name(self) -> str:
        """Human-readable model identifier."""


# ---------------------------------------------------------------------------
# Ollama backend
# ---------------------------------------------------------------------------

class OllamaClient(SmallModelClient):
    def __init__(
        self,
        model: str = "qwen2.5:3b",
        base_url: str = "http://localhost:11434",
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")

    @property
    def model_name(self) -> str:
        return self._model

    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
    ) -> str:
        url = f"{self._base_url}/api/chat"
        payload: dict = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": max_tokens},
        }
        try:
            response = _post_json(url, payload)
        except (urllib.error.URLError, socket.timeout, OSError) as e:
            raise ConsolidationError(f"Ollama not reachable: {e}") from e
        try:
            return response["message"]["content"]
        except (KeyError, TypeError) as e:
            raise ConsolidationError(f"Unexpected Ollama response shape: {e}") from e


# ---------------------------------------------------------------------------
# vLLM backend
# ---------------------------------------------------------------------------

class VLLMClient(SmallModelClient):
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000",
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")

    @property
    def model_name(self) -> str:
        return self._model

    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
    ) -> str:
        url = f"{self._base_url}/v1/chat/completions"
        payload: dict = {
            "model": self._model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        try:
            response = _post_json(url, payload)
        except (urllib.error.URLError, socket.timeout, OSError) as e:
            raise ConsolidationError(f"vLLM not reachable: {e}") from e
        try:
            return response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise ConsolidationError(f"Unexpected vLLM response shape: {e}") from e


# ---------------------------------------------------------------------------
# Generic OpenAI-compatible backend
# ---------------------------------------------------------------------------

class OpenAICompatibleClient(SmallModelClient):
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "",
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key

    @property
    def model_name(self) -> str:
        return self._model

    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
    ) -> str:
        url = f"{self._base_url}/v1/chat/completions"
        payload: dict = {
            "model": self._model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            response = _post_json(url, payload, headers=headers)
        except (urllib.error.URLError, socket.timeout, OSError) as e:
            raise ConsolidationError(f"API not reachable: {e}") from e
        try:
            return response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise ConsolidationError(f"Unexpected API response shape: {e}") from e


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ConsolidationDecision:
    action: Literal["merge", "keep_both", "supersede_a", "supersede_b"]
    merged_content: str  # empty string if action != "merge"
    reasoning: str


@dataclass
class ConsolidationResult:
    processed_pairs: int
    merged_count: int
    superseded_count: int
    kept_count: int
    entries_created: list[str] = field(default_factory=list)    # ids of new merged entries
    entries_superseded: list[str] = field(default_factory=list)  # ids superseded


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """你是记忆整理助手。你将比较两条记忆，判断是否需要合并或取舍。
只返回 JSON，不要其他内容。"""

USER_PROMPT_TEMPLATE = """请分析以下两条记忆：

[记忆 A] kind={kind_a}
{content_a}

[记忆 B] kind={kind_b}
{content_b}

判断规则：
- merge: 两条记忆高度重复，可合并为一条更完整的记忆
- supersede_a: B 比 A 更新更准确，A 应被取代
- supersede_b: A 比 B 更新更准确，B 应被取代
- keep_both: 两条记忆各有独特价值，都应保留

返回格式（严格 JSON）：
{{"action": "merge|keep_both|supersede_a|supersede_b", "merged_content": "(仅 merge 时填写)", "reasoning": "简短说明"}}"""

_VALID_ACTIONS: frozenset[str] = frozenset(
    {"merge", "keep_both", "supersede_a", "supersede_b"}
)


# ---------------------------------------------------------------------------
# MemoryConsolidator
# ---------------------------------------------------------------------------

class MemoryConsolidator:
    DEFAULT_SIMILARITY_THRESHOLD: float = 0.55

    def __init__(self, store: MemoryStore, model_client: SmallModelClient) -> None:
        self._store = store
        self._client = model_client

    def find_candidates(
        self,
        user_id: str,
        project_id: str | None = None,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> list[tuple[MemoryEntry, MemoryEntry]]:
        """Return same-kind entry pairs whose Jaccard similarity >= threshold."""
        entries = self._store.list_all(user_id, project_id=project_id)
        token_cache: dict[str, set[str]] = {
            e.id: _tokenize(e.content) for e in entries
        }
        pairs: list[tuple[MemoryEntry, MemoryEntry]] = []
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                ea, eb = entries[i], entries[j]
                if ea.kind != eb.kind:
                    continue
                sim = _jaccard(token_cache[ea.id], token_cache[eb.id])
                if sim >= similarity_threshold:
                    pairs.append((ea, eb))
        return pairs

    def consolidate_pair(
        self,
        entry_a: MemoryEntry,
        entry_b: MemoryEntry,
        actor: str = "consolidator",
    ) -> ConsolidationDecision:
        """Ask the small model to decide what to do with this pair."""
        prompt = USER_PROMPT_TEMPLATE.format(
            kind_a=entry_a.kind,
            content_a=entry_a.content,
            kind_b=entry_b.kind,
            content_b=entry_b.content,
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        reply = self._client.chat(messages)
        return self._parse_decision(reply)

    def _parse_decision(self, reply: str) -> ConsolidationDecision:
        """Parse the model JSON reply into a ConsolidationDecision."""
        try:
            data = json.loads(reply.strip())
        except json.JSONDecodeError:
            return ConsolidationDecision(
                action="keep_both",
                merged_content="",
                reasoning="parse_error",
            )
        action = data.get("action", "keep_both")
        if action not in _VALID_ACTIONS:
            action = "keep_both"
        merged_content = data.get("merged_content", "") if action == "merge" else ""
        reasoning = data.get("reasoning", "")
        return ConsolidationDecision(
            action=action,
            merged_content=merged_content,
            reasoning=reasoning,
        )

    def _apply_merge(
        self,
        entry_a: MemoryEntry,
        entry_b: MemoryEntry,
        decision: ConsolidationDecision,
        result: ConsolidationResult,
        actor: str,
    ) -> None:
        """Create a merged entry and delete both originals."""
        new_entry = MemoryEntry.create(
            user_id=entry_a.user_id,
            kind=entry_a.kind,
            content=decision.merged_content,
            source_type="consolidation",
            project_id=entry_a.project_id,
            derived_from=[entry_a.id, entry_b.id],
        )
        self._store.add(new_entry)
        self._store.delete(entry_a.id, cascade=False, actor=actor)
        self._store.delete(entry_b.id, cascade=False, actor=actor)
        result.merged_count += 1
        result.entries_created.append(new_entry.id)

    def _apply_supersede(
        self,
        kept: MemoryEntry,
        removed: MemoryEntry,
        result: ConsolidationResult,
        actor: str,
    ) -> None:
        """Delete the superseded entry and bump the surviving one."""
        self._store.delete(removed.id, cascade=False, actor=actor)
        self._store.update(kept.id, actor=actor)
        result.superseded_count += 1
        result.entries_superseded.append(removed.id)

    def _apply_decision(
        self,
        entry_a: MemoryEntry,
        entry_b: MemoryEntry,
        decision: ConsolidationDecision,
        result: ConsolidationResult,
        actor: str,
    ) -> None:
        """Dispatch to the appropriate apply helper based on action."""
        if decision.action == "merge":
            self._apply_merge(entry_a, entry_b, decision, result, actor)
        elif decision.action == "supersede_a":
            self._apply_supersede(kept=entry_b, removed=entry_a, result=result, actor=actor)
        elif decision.action == "supersede_b":
            self._apply_supersede(kept=entry_a, removed=entry_b, result=result, actor=actor)
        else:
            result.kept_count += 1

    def run(
        self,
        user_id: str,
        project_id: str | None = None,
        max_pairs: int = 20,
        actor: str = "consolidator",
    ) -> ConsolidationResult:
        """Run the full consolidation pipeline and return a summary result."""
        candidates = self.find_candidates(user_id, project_id)
        candidates = candidates[:max_pairs]
        result = ConsolidationResult(
            processed_pairs=len(candidates),
            merged_count=0,
            superseded_count=0,
            kept_count=0,
        )
        for entry_a, entry_b in candidates:
            decision = self.consolidate_pair(entry_a, entry_b, actor=actor)
            self._apply_decision(entry_a, entry_b, decision, result, actor)
        return result


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_model_client(config: dict) -> SmallModelClient:
    """Instantiate a SmallModelClient from a config dict.

    Required key: "type" — one of "ollama", "vllm", "openai_compatible".
    Additional keys are forwarded to the respective constructor.
    """
    client_type = config.get("type", "")
    if client_type == "ollama":
        return OllamaClient(
            model=config.get("model", "qwen2.5:3b"),
            base_url=config.get("base_url", "http://localhost:11434"),
        )
    if client_type == "vllm":
        return VLLMClient(
            model=config["model"],
            base_url=config.get("base_url", "http://localhost:8000"),
        )
    if client_type == "openai_compatible":
        return OpenAICompatibleClient(
            model=config["model"],
            base_url=config["base_url"],
            api_key=config.get("api_key", ""),
        )
    raise ValueError(
        f"Unknown client type: {client_type!r}. "
        "Valid types: 'ollama', 'vllm', 'openai_compatible'."
    )
