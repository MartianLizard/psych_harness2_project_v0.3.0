"""Shared loopback transport and model identity checks for a local Ollama server."""
from __future__ import annotations

import http.client
import json
import socket
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlparse

from .decision_models import InputTooLargeError, decode_json
from .local_model import (
    ConnectionFailureError,
    InvalidResponseError,
    LocalModelError,
    ModelUnavailableError,
    TimeoutFailureError,
    _open_loopback,
)


class RemoteModelError(LocalModelError, PermissionError):
    """The model runs, or may run, outside this machine."""


def full_name(model: str) -> str:
    return model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"


def validate_connection(model: str, endpoint: str, timeout_seconds: float) -> None:
    parsed = urlparse(endpoint)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Ollama endpoint must use http or https")
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise PermissionError("Only loopback Ollama endpoints are permitted")
    if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
        raise ValueError("Ollama endpoint must be a plain scheme, host and port")
    if not isinstance(model, str) or not model.strip() or model != model.strip():
        raise ValueError("model must be an exact Ollama model name")
    if model.lower().endswith((":cloud", "-cloud")):
        raise RemoteModelError(f"Cloud models are not permitted: {model}")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")


def request_json(endpoint: str, timeout: float, method: str, path: str, payload: bytes | None = None) -> tuple[Any, str]:
    request = urllib.request.Request(
        endpoint.rstrip("/") + path, data=payload, method=method,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with _open_loopback(request, timeout) as response:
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


def installed_models(endpoint: str, timeout: float) -> list[dict[str, Any]]:
    listing, _ = request_json(endpoint, timeout, "GET", "/api/tags")
    models = listing.get("models") if isinstance(listing, dict) else None
    if not isinstance(models, list):
        raise InvalidResponseError("Ollama model list is malformed")
    return [entry for entry in models if isinstance(entry, dict)]


def identify(endpoint: str, timeout: float, model: str, capability: str, expected_digest: str | None = None) -> dict[str, Any]:
    """Confirm the model is installed here, not remote and capable. Sends no text."""
    name = full_name(model)
    matches = [entry for entry in installed_models(endpoint, timeout) if name in {entry.get("name"), entry.get("model")}]
    if not matches:
        raise ModelUnavailableError(f"Model is not installed locally: {name} (it is never downloaded automatically)")
    if any(entry.get("remote_host") or entry.get("remote_model") for entry in matches):
        raise RemoteModelError(f"Model runs on a remote host; refusing to send text: {name}")
    entry = matches[0]
    digest = entry.get("digest")
    if len(matches) != 1 or not isinstance(digest, str) or not digest:
        raise InvalidResponseError(f"Cannot identify the installed model unambiguously: {name}")
    if expected_digest is not None and digest != expected_digest:
        raise ModelUnavailableError(f"Installed model digest differs from the expected digest: {name}")
    if capability not in (entry.get("capabilities") or []):
        raise ModelUnavailableError(f"Ollama does not list the {capability} capability for {name}")
    details = entry.get("details") if isinstance(entry.get("details"), dict) else {}
    return {
        "provider": "ollama", "model": name, "digest": digest,
        "quantization": details.get("quantization_level"), "parameter_size": details.get("parameter_size"),
    }
