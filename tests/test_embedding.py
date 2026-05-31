import sys
sys.path.insert(0, '/mnt/e/ai记忆系统/memory-core')
import pytest
from app.memory.embedding import (
    EmbeddingResult, EmbeddingBackend, NullEmbeddingBackend,
    OllamaEmbeddingBackend, VLLMEmbeddingBackend, OpenAICompatibleEmbeddingBackend,
    cosine_similarity, create_embedding_backend,
)


# ---------------------------------------------------------------------------
# cosine_similarity
# ---------------------------------------------------------------------------

def test_cosine_identical():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)


def test_cosine_orthogonal():
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_opposite():
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0, abs=0.001)


def test_cosine_zero_vector():
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


# ---------------------------------------------------------------------------
# NullEmbeddingBackend
# ---------------------------------------------------------------------------

def test_null_embed_returns_none():
    assert NullEmbeddingBackend().embed("hello") is None


def test_null_embed_batch_all_none():
    results = NullEmbeddingBackend().embed_batch(["a", "b"])
    assert all(item is None for item in results)


def test_null_model_name():
    assert NullEmbeddingBackend().model_name == "null"


def test_null_dimension():
    assert NullEmbeddingBackend().dimension is None


# ---------------------------------------------------------------------------
# EmbeddingResult
# ---------------------------------------------------------------------------

def test_embedding_result_creation():
    result = EmbeddingResult(embedding=[0.1, 0.2], model="test", dimension=2)
    assert result.embedding == [0.1, 0.2]
    assert result.model == "test"
    assert result.dimension == 2


# ---------------------------------------------------------------------------
# create_embedding_backend factory
# ---------------------------------------------------------------------------

def test_factory_null():
    backend = create_embedding_backend({"type": "null"})
    assert isinstance(backend, NullEmbeddingBackend)


def test_factory_ollama():
    backend = create_embedding_backend({"type": "ollama"})
    assert isinstance(backend, OllamaEmbeddingBackend)


def test_factory_vllm():
    backend = create_embedding_backend({"type": "vllm", "model": "m"})
    assert isinstance(backend, VLLMEmbeddingBackend)


def test_factory_openai():
    backend = create_embedding_backend({
        "type": "openai_compatible",
        "model": "m",
        "base_url": "http://x",
    })
    assert isinstance(backend, OpenAICompatibleEmbeddingBackend)


def test_factory_unknown():
    with pytest.raises(ValueError):
        create_embedding_backend({"type": "unknown"})


# ---------------------------------------------------------------------------
# HTTP backends fail gracefully on connection error
# ---------------------------------------------------------------------------

def test_ollama_connection_error():
    backend = OllamaEmbeddingBackend(base_url="http://127.0.0.1:19999")
    result = backend.embed("test")
    assert result is None


def test_vllm_connection_error():
    backend = VLLMEmbeddingBackend(model="m", base_url="http://127.0.0.1:19998")
    result = backend.embed("test")
    assert result is None


def test_openai_connection_error():
    backend = OpenAICompatibleEmbeddingBackend(model="m", base_url="http://127.0.0.1:19997")
    result = backend.embed("test")
    assert result is None


# ---------------------------------------------------------------------------
# Retrieval with embedding backend (integration)
# ---------------------------------------------------------------------------

def test_retriever_with_null_backend():
    from app.memory.sqlite_store import SQLiteMemoryStore
    from app.memory.retrieval import MemoryRetriever

    store = SQLiteMemoryStore(":memory:")
    result = MemoryRetriever(store, NullEmbeddingBackend()).retrieve("test", "u1")
    assert isinstance(result.entries, list)
