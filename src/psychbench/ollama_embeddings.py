"""Local embeddings from Ollama (``POST /api/embed``) with a content-addressed cache.

Vectors from different models, versions, sizes or instructions are never
compared: each set carries the ID of its embedding space.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .decision_models import InputTooLargeError
from .local_model import ConnectionFailureError, InvalidResponseError, TimeoutFailureError
from .ollama_client import full_name, identify, request_json, validate_connection


class IncompatibleEmbeddingsError(ValueError):
    """The vectors come from different embedding spaces."""


@dataclass(frozen=True)
class OllamaEmbeddingConfig:
    model: str
    endpoint: str = "http://127.0.0.1:11434"
    dimensions: int | None = None
    query_prefix: str = ""
    document_prefix: str = ""
    expected_digest: str | None = None
    batch_size: int = 32
    retries: int = 1
    timeout_seconds: float = 60.0
    cache_path: str | Path | None = None

    def __post_init__(self) -> None:
        validate_connection(self.model, self.endpoint, self.timeout_seconds)
        if self.batch_size < 1 or self.retries < 0 or (self.dimensions is not None and self.dimensions < 1):
            raise ValueError("Invalid embedding batch size, retry count or dimensions")


@dataclass(frozen=True)
class EmbeddingSet:
    space_id: str
    vectors: tuple[tuple[float, ...], ...]


def similarity_matrix(left: EmbeddingSet, right: EmbeddingSet) -> list[list[float]]:
    """Cosine similarity; vectors are stored with unit length."""
    if left.space_id != right.space_id:
        raise IncompatibleEmbeddingsError("Embeddings from different models or settings cannot be compared")
    return [[sum(a * b for a, b in zip(x, y, strict=True)) for y in right.vectors] for x in left.vectors]


def _hash(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()


class OllamaEmbeddingAdapter:
    def __init__(self, config: OllamaEmbeddingConfig):
        self.config = config
        self.requests = 0
        self.cache_hits = 0

    def identify_model(self) -> dict[str, Any]:
        config = self.config
        return identify(config.endpoint, config.timeout_seconds, config.model, "embedding", config.expected_digest)

    def _cache(self) -> sqlite3.Connection | None:
        if self.config.cache_path is None:
            return None
        path = Path(self.config.cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path)
        # Holds hashes and vectors only, never the text.
        connection.execute("CREATE TABLE IF NOT EXISTS ollama_embedding_cache (cache_key TEXT PRIMARY KEY, vector_json TEXT NOT NULL)")
        return connection

    def _normalized(self, vector: Any) -> tuple[float, ...]:
        if not isinstance(vector, list) or not vector or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in vector
        ):
            raise InvalidResponseError("Embedding must be a non-empty list of finite numbers")
        if self.config.dimensions is not None and len(vector) != self.config.dimensions:
            raise InvalidResponseError(f"Embedding has {len(vector)} dimensions, expected {self.config.dimensions}")
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            raise InvalidResponseError("Embedding vector is zero")
        return tuple(value / norm for value in vector)

    def _request(self, texts: list[str]) -> list[tuple[float, ...]]:
        # truncate=false: a cut text would silently get a wrong vector.
        payload: dict[str, Any] = {"model": full_name(self.config.model), "input": texts, "truncate": False}
        if self.config.dimensions is not None:
            payload["dimensions"] = self.config.dimensions
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        for attempt in range(self.config.retries + 1):
            try:
                self.requests += 1
                response, _ = request_json(self.config.endpoint, self.config.timeout_seconds, "POST", "/api/embed", body)
                break
            except (ConnectionFailureError, TimeoutFailureError):
                if attempt == self.config.retries:
                    raise
        vectors = response.get("embeddings") if isinstance(response, dict) else None
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise InvalidResponseError("Embedding count does not match the request")
        answered = response.get("model")
        if not isinstance(answered, str) or full_name(answered) != full_name(self.config.model):
            raise InvalidResponseError("Ollama embedded with a different model")
        return [self._normalized(vector) for vector in vectors]

    def embed(self, texts: Sequence[str], role: str) -> EmbeddingSet:
        """Embed texts as ``query`` or ``document``; a changed model or setting never reuses old vectors."""
        if role not in {"query", "document"}:
            raise ValueError("role must be query or document")
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding inputs must be non-empty texts")
        config = self.config
        model = self.identify_model()
        settings = [model["model"], model["digest"], config.dimensions]
        prefix = config.query_prefix if role == "query" else config.document_prefix
        inputs = [prefix + text for text in texts]
        keys = {text: _hash(*settings, text) for text in inputs}
        found: dict[str, tuple[float, ...]] = {}
        cache = self._cache()
        try:
            if cache is not None:
                for text, key in keys.items():
                    row = cache.execute("SELECT vector_json FROM ollama_embedding_cache WHERE cache_key=?", (key,)).fetchone()
                    if row is not None:
                        found[text] = self._normalized(json.loads(row[0]))
                self.cache_hits += len(found)
            missing = [text for text in keys if text not in found]
            for start in range(0, len(missing), config.batch_size):
                batch = missing[start:start + config.batch_size]
                vectors = self._request(batch)
                found.update(zip(batch, vectors, strict=True))
                if cache is not None:
                    with cache:
                        cache.executemany(
                            "INSERT OR REPLACE INTO ollama_embedding_cache VALUES (?, ?)",
                            [(keys[text], json.dumps(vector)) for text, vector in zip(batch, vectors, strict=True)],
                        )
        finally:
            if cache is not None:
                cache.close()
        sizes = {len(vector) for vector in found.values()}
        if len(sizes) != 1:
            raise InvalidResponseError("Embeddings have inconsistent dimensions")
        space = _hash(*settings, sizes.pop(), config.query_prefix, config.document_prefix)
        return EmbeddingSet(space, tuple(found[text] for text in inputs))


__all__ = [
    "EmbeddingSet", "IncompatibleEmbeddingsError", "InputTooLargeError", "OllamaEmbeddingAdapter",
    "OllamaEmbeddingConfig", "similarity_matrix",
]
