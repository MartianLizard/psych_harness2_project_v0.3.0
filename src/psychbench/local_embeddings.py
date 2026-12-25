"""Loopback-only OpenAI-compatible embedding inference with an optional SQLite cache."""
from __future__ import annotations

import hashlib
import json
import math
import socket
import sqlite3
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from urllib.parse import urlparse

from .local_model import ConnectionFailureError, InvalidResponseError, TimeoutFailureError
from .semantic_matching import LocalEmbeddingAdapter


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class LocalEmbeddingConfig:
    endpoint: str
    model_id: str
    model_revision: str
    cache_path: str | Path | None = None
    timeout_seconds: float = 60.0
    batch_size: int = 64

    def __post_init__(self) -> None:
        parsed = urlparse(self.endpoint)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError("Embedding endpoint must use http or https")
        if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise PermissionError("Only loopback local embedding endpoints are permitted")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Embedding endpoint must not contain credentials, query, or fragment components")
        if not self.model_id or not self.model_revision:
            raise ValueError("model_id and model_revision are required for embedding provenance")
        if self.timeout_seconds <= 0 or self.batch_size < 1:
            raise ValueError("timeout_seconds and batch_size must be positive")


class LocalOpenAIEmbeddingAdapter(LocalEmbeddingAdapter):
    """Calls a loopback OpenAI-compatible `/v1/embeddings` endpoint only."""

    def __init__(self, config: LocalEmbeddingConfig):
        self.config = config

    @staticmethod
    def _text_key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _cache_connection(self) -> sqlite3.Connection | None:
        if self.config.cache_path is None:
            return None
        path = Path(self.config.cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path)
        connection.execute(
            "CREATE TABLE IF NOT EXISTS embedding_cache ("
            "endpoint TEXT NOT NULL, model_id TEXT NOT NULL, model_revision TEXT NOT NULL, text_sha256 TEXT NOT NULL, "
            "vector_json TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, "
            "PRIMARY KEY(endpoint, model_id, model_revision, text_sha256))"
        )
        connection.commit()
        return connection

    def _request(self, texts: Sequence[str]) -> list[list[float]]:
        endpoint = self.config.endpoint.rstrip("/") + "/v1/embeddings"
        payload = json.dumps({"model": self.config.model_id, "input": list(texts)}, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
            with opener.open(request, timeout=self.config.timeout_seconds) as response:
                if getattr(response, "status", 200) != 200:
                    raise ConnectionFailureError(f"Local embedding endpoint returned HTTP {response.status}")
                raw = response.read()
        except urllib.error.HTTPError as exc:
            raise ConnectionFailureError(f"Local embedding HTTP failure: {exc.code}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise TimeoutFailureError("Local embedding request timed out") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise TimeoutFailureError("Local embedding request timed out") from exc
            raise ConnectionFailureError(f"Could not connect to local embedding endpoint: {exc.reason}") from exc

        try:
            result = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InvalidResponseError("Local embedding endpoint returned invalid JSON") from exc
        data = result.get("data") if isinstance(result, dict) else None
        if not isinstance(data, list) or len(data) != len(texts):
            raise InvalidResponseError("Embedding response data length does not match request")
        indexed: list[list[float] | None] = [None] * len(texts)
        for entry in data:
            if not isinstance(entry, dict):
                raise InvalidResponseError("Embedding response entries must be objects")
            index = entry.get("index")
            vector = entry.get("embedding")
            if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(texts) or indexed[index] is not None:
                raise InvalidResponseError("Embedding response contains an invalid or duplicate index")
            if not isinstance(vector, list) or not vector:
                raise InvalidResponseError("Embedding vector must be a non-empty numeric array")
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in vector):
                raise InvalidResponseError("Embedding vector contains a non-finite or non-numeric value")
            indexed[index] = [float(value) for value in vector]
        if any(vector is None for vector in indexed):
            raise InvalidResponseError("Embedding response omitted one or more vectors")
        dimensions = {len(vector) for vector in indexed if vector is not None}
        if len(dimensions) != 1:
            raise InvalidResponseError("Embedding response vectors have inconsistent dimensions")
        return [vector for vector in indexed if vector is not None]

    def embed(self, claims: Sequence[str], model_id: str, model_revision: str = "local") -> list[list[float]]:
        if model_id != self.config.model_id or model_revision != self.config.model_revision:
            raise ValueError("Requested embedding model identity does not match adapter configuration")
        if any(not isinstance(text, str) for text in claims):
            raise ValueError("Embedding inputs must be strings")
        texts = list(claims)
        if not texts:
            return []

        keys = {text: self._text_key(text) for text in set(texts)}
        vectors_by_key: dict[str, list[float]] = {}
        connection = self._cache_connection()
        try:
            if connection is not None:
                for key in set(keys.values()):
                    cached = connection.execute(
                        "SELECT vector_json FROM embedding_cache WHERE endpoint=? AND model_id=? AND model_revision=? AND text_sha256=?",
                        (self.config.endpoint, model_id, model_revision, key),
                    ).fetchone()
                    if cached is not None:
                        vector = json.loads(cached[0])
                        if (
                            not isinstance(vector, list)
                            or not vector
                            or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in vector)
                        ):
                            raise InvalidResponseError("Embedding cache contains an invalid vector")
                        vectors_by_key[key] = [float(value) for value in vector]

            missing_texts = []
            missing_keys = set()
            for text in texts:
                key = keys[text]
                if key not in vectors_by_key and key not in missing_keys:
                    missing_texts.append(text)
                    missing_keys.add(key)
            for start in range(0, len(missing_texts), self.config.batch_size):
                batch = missing_texts[start:start + self.config.batch_size]
                vectors = self._request(batch)
                for text, vector in zip(batch, vectors, strict=True):
                    key = keys[text]
                    vectors_by_key[key] = vector
                    if connection is not None:
                        connection.execute(
                            "INSERT OR REPLACE INTO embedding_cache(endpoint, model_id, model_revision, text_sha256, vector_json) VALUES (?, ?, ?, ?, ?)",
                            (self.config.endpoint, model_id, model_revision, key, json.dumps(vector, separators=(",", ":"))),
                        )
                if connection is not None:
                    connection.commit()
        finally:
            if connection is not None:
                connection.close()
        if len({len(vector) for vector in vectors_by_key.values()}) > 1:
            raise InvalidResponseError("Cached and newly generated embedding dimensions differ")
        return [vectors_by_key[keys[text]] for text in texts]
