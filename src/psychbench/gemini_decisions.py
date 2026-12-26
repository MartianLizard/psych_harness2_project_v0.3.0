"""Locked adapter for Google's Gemini Decision 2 (``POST /v1beta/decisions``).

This is the only module that sends text off the machine. It accepts nothing but
the texts of one validated PsychBench run, and only when the safety setting, the
caller's explicit consent, a task limit and an API key are all present.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import socket
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import load_project_config
from .decision_models import (
    ContentBlockedError,
    DecisionModelLimits,
    DecisionQuestion,
    InputTooLargeError,
    TypedDecisionAdapter,
    candidate_state,
    decode_json,
)
from .decision_runs import load_candidate_tasks
from .local_model import (
    ConnectionFailureError,
    InvalidResponseError,
    ModelUnavailableError,
    TimeoutFailureError,
    _NoRedirectHandler,
)
from .validation import validate_run

MODEL = "gemini-decision-2"
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/decisions"
API_KEY_VARIABLE = "GEMINI_API_KEY"
SAFETY_SETTING = "gemini_synthetic_decisions_enabled"

_API_KEY = re.compile(r"[A-Za-z0-9_.\-]{20,512}")
_QUESTION_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_BLOCK_CODES = {"safety", "prohibited_content", "blocklist", "image_safety", "content_blocked"}


def _state_hash(task: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(candidate_state(task), ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


class GeminiDecisionAdapter(TypedDecisionAdapter):
    """Ask typed questions about the texts of one validated synthetic run."""

    limits = DecisionModelLimits(max_questions=1000)
    # The documented limit is 262,144 tokens; a token is at least one byte.
    max_request_bytes = 250_000
    # Google reports rounded probabilities; its own example sums to 1.01.
    tolerance = 0.02

    def __init__(
        self,
        run_path: str | Path,
        *,
        allow_cloud: bool,
        max_tasks: int,
        project_root: str | Path | None = None,
        timeout_seconds: float = 60.0,
    ):
        if load_project_config(project_root).safety[SAFETY_SETTING] is not True:
            raise PermissionError(f"Gemini is locked: {SAFETY_SETTING} is false in configs/safety.yaml")
        if allow_cloud is not True:
            raise PermissionError("Gemini is locked: sending texts to Google needs explicit consent (--allow-cloud)")
        if isinstance(max_tasks, bool) or not isinstance(max_tasks, int) or max_tasks < 1:
            raise PermissionError("Gemini is locked: a positive task limit is required (--max-tasks)")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        # A foreign or edited dataset has no matching private stores and fingerprint.
        validate_run(run_path)
        self.tasks = load_candidate_tasks(run_path)
        single = [task for task in self.tasks if task["task_type"] == "single_text"]
        if len(single) > max_tasks:
            raise PermissionError(f"The run has {len(single)} single-text tasks, more than --max-tasks {max_tasks}; nothing was sent")
        key = os.environ.get(API_KEY_VARIABLE, "")
        if not _API_KEY.fullmatch(key):
            raise PermissionError(f"{API_KEY_VARIABLE} is missing or malformed")
        self._api_key = key
        self._timeout = timeout_seconds
        self._allowed = {_state_hash(task) for task in single}

    def identify_model(self) -> dict[str, Any]:
        # Google lists no dated version, so results cannot be tied to one build.
        return {"provider": "gemini", "model": MODEL, "digest": None}

    def evaluate(self, task: Mapping[str, Any], questions: Sequence[DecisionQuestion]) -> dict[str, Any]:
        if _state_hash(task) not in self._allowed:
            raise PermissionError("Only texts of the validated synthetic run may be sent to Google")
        return super().evaluate(task, questions)

    def _encode(self, state: dict[str, Any], questions: Sequence[DecisionQuestion]) -> bytes:
        encoded = {}
        for question in questions:
            if not _QUESTION_ID.fullmatch(question.question_id):
                raise ValueError("Gemini question IDs must be 1-64 ASCII letters, digits, '_' or '-'")
            body = question.payload()
            if question.type == "noul" and question.criteria is not None:
                body["criteria"] = {f"{key}_description": text for key, text in question.criteria.items()}
            elif question.type == "choice":
                body["criteria"] = {key: text or "" for key, text in question.criteria.items()}
            encoded[question.question_id] = body
        return json.dumps(
            {"model": MODEL, "input": json.dumps(state, ensure_ascii=False), "questions": encoded}, ensure_ascii=False,
        ).encode("utf-8")

    def _ask(self, body: bytes) -> tuple[Any, str]:
        request = urllib.request.Request(ENDPOINT, data=body, method="POST", headers={
            "Content-Type": "application/json", "Accept": "application/json", "x-goog-api-key": self._api_key,
        })
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
        try:
            with opener.open(request, timeout=self._timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            raise self._http_error(exc) from None
        except (TimeoutError, socket.timeout):
            raise TimeoutFailureError("Gemini request timed out") from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise TimeoutFailureError("Gemini request timed out") from None
            raise ConnectionFailureError(f"Could not connect to Gemini: {type(exc.reason).__name__}") from None
        except (OSError, http.client.HTTPException) as exc:
            raise ConnectionFailureError(f"Gemini connection failed: {type(exc).__name__}") from None
        return decode_json(raw)

    @staticmethod
    def _http_error(exc: urllib.error.HTTPError) -> Exception:
        """Map an error without repeating the server's message, which may echo input."""
        try:
            error = json.loads(exc.read(65536)).get("error")
            code = error.get("code") if isinstance(error, dict) else None
        except (ValueError, AttributeError, OSError, http.client.HTTPException):
            code = None
        finally:
            exc.close()
        if exc.code == 400 and isinstance(code, str) and code in _BLOCK_CODES:
            return ContentBlockedError(f"Google's safety filter refused the input ({code})")
        if exc.code == 413:
            return InputTooLargeError("Gemini rejected the request as too large")
        if exc.code in {401, 403}:
            return ModelUnavailableError(f"Gemini refused the API key or access (HTTP {exc.code})")
        if exc.code == 404:
            return ModelUnavailableError("Gemini endpoint or model unavailable (HTTP 404)")
        return ConnectionFailureError(f"Gemini returned HTTP {exc.code}")

    def _check_response(self, response: dict[str, Any]) -> None:
        answered = response.get("model")
        if answered is not None and answered not in {MODEL, f"models/{MODEL}"}:
            raise InvalidResponseError("Gemini answered with a different model")
