from __future__ import annotations

import abc
import json
import math
import socket
import urllib.request
import urllib.error
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Helper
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
# Data class
# ---------------------------------------------------------------------------

@dataclass
class EmbeddingResult:
    embedding: list[float]
    model: str
    dimension: int


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class EmbeddingBackend(abc.ABC):
    """Protocol for pluggable embedding backends."""

    @abc.abstractmethod
    def embed(self, text: str) -> EmbeddingResult | None:
        """Return an EmbeddingResult or None if embedding fails or is unavailable."""
        ...

    def embed_batch(self, texts: list[str]) -> list[EmbeddingResult | None]:
        """Embed a list of texts. Default: sequential calls to embed()."""
        return [self.embed(t) for t in texts]

    @property
    @abc.abstractmethod
    def model_name(self) -> str:
        ...

    @property
    @abc.abstractmethod
    def dimension(self) -> int | None:
        """Return vector dimension, or None if unknown before the first call."""
        ...


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors. Returns 0.0 if either norm is zero."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# Null backend
# ---------------------------------------------------------------------------

class NullEmbeddingBackend(EmbeddingBackend):
    """No-op backend. Always returns None. Safe default when no model is configured."""

    def embed(self, text: str) -> EmbeddingResult | None:
        return None

    def embed_batch(self, texts: list[str]) -> list[EmbeddingResult | None]:
        return [None] * len(texts)

    @property
    def model_name(self) -> str:
        return "null"

    @property
    def dimension(self) -> int | None:
        return None


# ---------------------------------------------------------------------------
# Ollama backend
# ---------------------------------------------------------------------------

class OllamaEmbeddingBackend(EmbeddingBackend):
    """Embedding backend backed by a local Ollama instance."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._dimension: int | None = None

    def embed(self, text: str) -> EmbeddingResult | None:
        url = f"{self._base_url}/api/embeddings"
        payload = {"model": self._model, "prompt": text}
        try:
            response = _post_json(url, payload)
            vector: list[float] = response["embedding"]
            dim = len(vector)
            self._dimension = dim
            return EmbeddingResult(embedding=vector, model=self._model, dimension=dim)
        except (urllib.error.URLError, socket.timeout, OSError,
                KeyError, TypeError, json.JSONDecodeError):
            return None

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimension(self) -> int | None:
        return self._dimension


# ---------------------------------------------------------------------------
# vLLM backend (OpenAI-compatible)
# ---------------------------------------------------------------------------

class VLLMEmbeddingBackend(EmbeddingBackend):
    """Embedding backend backed by a vLLM server (OpenAI-compatible /v1/embeddings)."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000",
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._dimension: int | None = None

    def embed(self, text: str) -> EmbeddingResult | None:
        url = f"{self._base_url}/v1/embeddings"
        payload = {"model": self._model, "input": text}
        try:
            response = _post_json(url, payload)
            vector: list[float] = response["data"][0]["embedding"]
            dim = len(vector)
            self._dimension = dim
            return EmbeddingResult(embedding=vector, model=self._model, dimension=dim)
        except (urllib.error.URLError, socket.timeout, OSError,
                KeyError, IndexError, TypeError, json.JSONDecodeError):
            return None

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimension(self) -> int | None:
        return self._dimension


# ---------------------------------------------------------------------------
# Generic OpenAI-compatible backend
# ---------------------------------------------------------------------------

class OpenAICompatibleEmbeddingBackend(EmbeddingBackend):
    """
    Embedding backend for any OpenAI-compatible /v1/embeddings endpoint
    (e.g. OpenAI, Azure, Qiniu, local proxies).
    """

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "",
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._dimension: int | None = None

    def _build_headers(self) -> dict | None:
        if self._api_key:
            return {"Authorization": f"Bearer {self._api_key}"}
        return None

    def embed(self, text: str) -> EmbeddingResult | None:
        url = f"{self._base_url}/v1/embeddings"
        payload = {"model": self._model, "input": text}
        headers = self._build_headers()
        try:
            response = _post_json(url, payload, headers=headers)
            vector: list[float] = response["data"][0]["embedding"]
            dim = len(vector)
            self._dimension = dim
            return EmbeddingResult(embedding=vector, model=self._model, dimension=dim)
        except (urllib.error.URLError, socket.timeout, OSError,
                KeyError, IndexError, TypeError, json.JSONDecodeError):
            return None

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimension(self) -> int | None:
        return self._dimension


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_embedding_backend(config: dict) -> EmbeddingBackend:
    """
    Instantiate an EmbeddingBackend from a config dict.

    Required key:
        "type": "null" | "ollama" | "vllm" | "openai_compatible"

    Backend-specific optional keys:
        ollama:            model, base_url
        vllm:              model (required), base_url
        openai_compatible: model (required), base_url (required), api_key
    """
    backend_type: str = config.get("type", "null")

    if backend_type == "null":
        return NullEmbeddingBackend()

    if backend_type == "ollama":
        kwargs: dict = {}
        if "model" in config:
            kwargs["model"] = config["model"]
        if "base_url" in config:
            kwargs["base_url"] = config["base_url"]
        return OllamaEmbeddingBackend(**kwargs)

    if backend_type == "vllm":
        return VLLMEmbeddingBackend(
            model=config["model"],
            base_url=config.get("base_url", "http://localhost:8000"),
        )

    if backend_type == "openai_compatible":
        return OpenAICompatibleEmbeddingBackend(
            model=config["model"],
            base_url=config["base_url"],
            api_key=config.get("api_key", ""),
        )

    raise ValueError(
        f"Unknown embedding backend type: {backend_type!r}. "
        "Valid types: 'null', 'ollama', 'vllm', 'openai_compatible'."
    )
