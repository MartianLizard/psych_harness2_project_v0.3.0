"""Typed decision questions for a local Ollama server (``POST /v1/systemone``).

A loopback address alone does not keep text local: Ollama can forward requests
for cloud models. Before any text is sent, the adapter therefore asks the server
for its model list and refuses models that are remote, missing or unverifiable.

Answers are raw model scores, never calibrated probabilities of correctness, and
the endpoint returns no evidence quotes. The adapter never downloads a model,
never falls back to a chat completion and never retries on its own.
"""
from __future__ import annotations

import http.client
import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Sequence
from urllib.parse import urlparse

from .decision_models import (
    DecisionModelLimits,
    DecisionQuestion,
    InputTooLargeError,
    TypedDecisionAdapter,
    decode_json,
)
from .local_model import (
    ConnectionFailureError,
    InvalidResponseError,
    LocalModelError,
    ModelUnavailableError,
    TimeoutFailureError,
    _open_loopback,
)

MAX_QUESTIONS_PER_REQUEST = 64
MAX_REQUEST_BYTES = 64 * 1024


class RemoteModelError(LocalModelError, PermissionError):
    """The model runs, or may run, outside this machine."""


# Laya's model page documents 2-26 options and a 512-token budget per question,
# beyond which the state is truncated. 1500 characters is a cautious estimate for
# English text (about 3 characters per token), not an exact token count.
KNOWN_LIMITS = {"laya": DecisionModelLimits(max_options=26, max_input_characters=1500)}


@dataclass(frozen=True)
class OllamaDecisionConfig:
    model: str
    endpoint: str = "http://127.0.0.1:11434"
    expected_digest: str | None = None
    timeout_seconds: float = 60.0
    limits: DecisionModelLimits | None = None

    def __post_init__(self) -> None:
        parsed = urlparse(self.endpoint)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError("Ollama endpoint must use http or https")
        if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise PermissionError("Only loopback Ollama endpoints are permitted")
        if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
            raise ValueError("Ollama endpoint must be a plain scheme, host and port")
        if not isinstance(self.model, str) or not self.model.strip() or self.model != self.model.strip():
            raise ValueError("model must be an exact Ollama model name")
        if self.model.lower().endswith((":cloud", "-cloud")):
            raise RemoteModelError(f"Cloud models are not permitted: {self.model}")
        if self.limits is not None and self.limits.max_questions > MAX_QUESTIONS_PER_REQUEST:
            raise ValueError(f"Ollama accepts at most {MAX_QUESTIONS_PER_REQUEST} questions per request")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

    @property
    def full_name(self) -> str:
        return _full_name(self.model)

    @property
    def effective_limits(self) -> DecisionModelLimits:
        if self.limits is not None:
            return self.limits
        return KNOWN_LIMITS.get(self.full_name.rsplit(":", 1)[0], DecisionModelLimits())


def _full_name(model: str) -> str:
    return model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"


class OllamaDecisionAdapter(TypedDecisionAdapter):
    """Ask typed questions about one candidate-visible task."""

    max_request_bytes = MAX_REQUEST_BYTES

    def __init__(self, config: OllamaDecisionConfig):
        self.config = config
        self.limits = config.effective_limits

    def _request(self, method: str, path: str, body: bytes | None = None) -> tuple[Any, str]:
        request = urllib.request.Request(
            self.config.endpoint.rstrip("/") + path,
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method=method,
        )
        try:
            with _open_loopback(request, self.config.timeout_seconds) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            exc.close()
            if exc.code in {404, 503}:
                raise ModelUnavailableError(f"Ollama endpoint or model unavailable (HTTP {exc.code})") from exc
            if exc.code == 413:
                raise InputTooLargeError("Ollama rejected the request as too large") from exc
            raise ConnectionFailureError(f"Ollama returned HTTP {exc.code}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise TimeoutFailureError("Ollama request timed out") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise TimeoutFailureError("Ollama request timed out") from exc
            raise ConnectionFailureError(f"Could not connect to Ollama: {exc.reason}") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise ConnectionFailureError(f"Ollama connection failed: {exc}") from exc
        return decode_json(raw)

    def identify_model(self) -> dict[str, Any]:
        """Confirm the model is installed here and not remote. Sends no text."""
        listing, _ = self._request("GET", "/api/tags")
        models = listing.get("models") if isinstance(listing, dict) else None
        if not isinstance(models, list):
            raise InvalidResponseError("Ollama model list is malformed")
        name = self.config.full_name
        matches = [
            entry for entry in models
            if isinstance(entry, dict) and name in {entry.get("name"), entry.get("model")}
        ]
        if not matches:
            raise ModelUnavailableError(f"Model is not installed locally: {name} (it is never downloaded automatically)")
        for entry in matches:
            if entry.get("remote_host") or entry.get("remote_model"):
                raise RemoteModelError(f"Model runs on a remote host; refusing to send text: {name}")
        entry = matches[0]
        digest = entry.get("digest")
        if len(matches) != 1 or not isinstance(digest, str) or not digest:
            raise InvalidResponseError(f"Cannot identify the installed model unambiguously: {name}")
        if self.config.expected_digest is not None and digest != self.config.expected_digest:
            raise ModelUnavailableError(f"Installed model digest differs from the expected digest: {name}")
        if "decision" not in (entry.get("capabilities") or []):
            raise ModelUnavailableError(f"Ollama does not list the decision capability for {name}")
        return {"provider": "ollama", "model": name, "digest": digest}

    def _encode(self, state: dict[str, Any], questions: Sequence[DecisionQuestion]) -> bytes:
        return json.dumps({
            "model": self.config.full_name,
            "state": state,
            "questions": {question.question_id: question.payload() for question in questions},
        }, ensure_ascii=False).encode("utf-8")

    def _ask(self, body: bytes) -> tuple[Any, str]:
        return self._request("POST", "/v1/systemone", body)

    def _check_response(self, response: dict[str, Any]) -> None:
        answered = response.get("model")
        if not isinstance(answered, str) or _full_name(answered) != self.config.full_name:
            raise InvalidResponseError("Ollama answered with a different model")
