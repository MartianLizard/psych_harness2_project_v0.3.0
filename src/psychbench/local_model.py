"""Local llama.cpp/OpenAI-compatible inference backend.

This module deliberately permits only loopback HTTP endpoints.  It performs
structured JSON parsing and schema validation but never sends oracle fields.
"""
from __future__ import annotations

import hashlib
import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from jsonschema import Draft202012Validator


class LocalModelError(RuntimeError):
    """Base class for explicit local-model failures."""


class ModelUnavailableError(LocalModelError): pass
class ConnectionFailureError(LocalModelError): pass
class TimeoutFailureError(LocalModelError): pass
class InvalidResponseError(LocalModelError): pass
class InvalidJSONError(LocalModelError): pass
class SchemaValidationError(LocalModelError): pass
class IncompleteGenerationError(LocalModelError): pass


@dataclass(frozen=True)
class LocalModelConfig:
    provider: str
    model_id: str
    model_version: str
    endpoint: str
    model_file: str | None = None
    context_length: int = 4096
    temperature: float = 0.0
    max_output_tokens: int = 2048
    timeout_seconds: float = 60.0
    structured_output: bool = True

    def __post_init__(self) -> None:
        if self.provider != "llamacpp":
            raise ValueError("Only the llamacpp provider is implemented")
        parsed = urlparse(self.endpoint)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError("Local endpoint must use http or https")
        if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise PermissionError("Only loopback local model endpoints are permitted")
        if not (0.0 <= self.temperature <= 2.0):
            raise ValueError("temperature must be in [0,2]")
        if self.context_length < 128 or self.max_output_tokens < 1:
            raise ValueError("Invalid context length or maximum output tokens")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

    def canonical_config_hash(self) -> str:
        payload = {
            "provider": self.provider,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "endpoint": self.endpoint,
            "model_file": self.model_file,
            "context_length": self.context_length,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "timeout_seconds": self.timeout_seconds,
            "structured_output": self.structured_output,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def _response_text(result: dict[str, Any]) -> str:
    choices = result.get("choices")
    if not isinstance(choices, list) or not choices:
        raise InvalidResponseError("Response has no choices")
    choice = choices[0]
    message = choice.get("message") if isinstance(choice, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if content is None:
        text = choice.get("text") if isinstance(choice, dict) else None
        content = text
    if not isinstance(content, str):
        raise InvalidResponseError("Response content is not text")
    return content


def _extract_json(content: str) -> dict[str, Any]:
    stripped = content.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if "\n" in stripped:
            stripped = stripped.split("\n", 1)[1]
        stripped = stripped.rsplit("```", 1)[0].strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise InvalidJSONError(f"Model returned invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise InvalidJSONError("Top-level model output must be a JSON object")
    return value


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# Built once: every new opener loads the TLS certificates, about 50 ms per request.
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())


def _open_loopback(request: urllib.request.Request, timeout: float) -> Any:
    """Open a loopback request directly: no environment proxies and no redirects."""
    return _LOOPBACK_OPENER.open(request, timeout=timeout)


class LlamaCppAdapter:
    """OpenAI-compatible /v1/chat/completions client for a loopback llama.cpp server."""

    def __init__(self, config: LocalModelConfig):
        self.config = config

    def annotate(self, task: dict[str, Any], prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        return self._request(task, prompt, schema)

    def verify(self, task: dict[str, Any], annotation: dict[str, Any], prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        payload = {"task": task, "proposed_annotation": annotation}
        return self._request(payload, prompt, schema)

    def _request(self, payload: Any, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        endpoint = self.config.endpoint.rstrip("/") + "/v1/chat/completions"
        request_payload: dict[str, Any] = {
            "model": self.config.model_id,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True)},
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_output_tokens,
            "stream": False,
        }
        if self.config.structured_output:
            request_payload["response_format"] = {"type": "json_object"}

        request = urllib.request.Request(
            endpoint,
            data=json.dumps(request_payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with _open_loopback(request, self.config.timeout_seconds) as response:
                status = response.status
                raw = response.read()
        except urllib.error.HTTPError as exc:
            if exc.code in {404, 503}:
                raise ModelUnavailableError(f"Local model unavailable (HTTP {exc.code})") from exc
            raise ConnectionFailureError(f"Local model HTTP failure: {exc.code}") from exc
        except TimeoutError as exc:
            raise TimeoutFailureError("Local model request timed out") from exc
        except socket.timeout as exc:
            raise TimeoutFailureError("Local model request timed out") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError) or isinstance(exc.reason, socket.timeout):
                raise TimeoutFailureError("Local model request timed out") from exc
            raise ConnectionFailureError(f"Could not connect to local model: {exc.reason}") from exc

        if status != 200:
            raise ConnectionFailureError(f"Local model returned HTTP {status}")
        try:
            response_obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InvalidResponseError("Local model returned invalid HTTP JSON") from exc

        choices = response_obj.get("choices")
        if choices and isinstance(choices[0], dict):
            finish_reason = choices[0].get("finish_reason")
            if finish_reason in {"length", "content_filter"}:
                raise IncompleteGenerationError(f"Incomplete generation: {finish_reason}")
        content = _response_text(response_obj)
        value = _extract_json(content)
        try:
            Draft202012Validator(schema).validate(value)
        except Exception as exc:
            raise SchemaValidationError(f"Structured model response failed schema validation: {exc}") from exc
        return {
            "output": value,
            "raw_output": content,
            "inference": {
                "provider": self.config.provider,
                "model_id": self.config.model_id,
                "model_version": self.config.model_version,
                "config_hash": self.config.canonical_config_hash(),
                "endpoint": self.config.endpoint,
                "temperature": self.config.temperature,
                "max_output_tokens": self.config.max_output_tokens,
                "context_length": self.config.context_length,
                "structured_output_requested": self.config.structured_output,
            },
        }
