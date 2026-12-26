"""Typed decision questions for a local Ollama server (``POST /v1/systemone``).

A loopback address alone does not keep text local: Ollama can forward requests
for cloud models. Before any text is sent, the adapter therefore asks the server
for its model list and refuses models that are remote, missing or unverifiable.

Answers are raw model scores, never calibrated probabilities of correctness, and
the endpoint returns no evidence quotes. The adapter never downloads a model,
never falls back to a chat completion and never retries on its own.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import math
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

from .local_model import (
    ConnectionFailureError,
    InvalidResponseError,
    LocalModelError,
    ModelUnavailableError,
    TimeoutFailureError,
    _open_loopback,
)

QUESTION_TYPES = ("noul", "choice", "score")
MAX_QUESTIONS_PER_REQUEST = 64
MAX_REQUEST_BYTES = 64 * 1024
_QUESTION_ID = re.compile(r"[A-Za-z0-9_.-]{1,100}")
_TOLERANCE = 0.01


class RemoteModelError(LocalModelError, PermissionError):
    """The model runs, or may run, outside this machine."""


class InputTooLargeError(LocalModelError, ValueError):
    """The input exceeds a limit and would be rejected or silently truncated."""


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DecisionQuestion:
    """One typed question.

    ``criteria`` depends on the type: ``noul`` takes optional ``true``/``false``
    descriptions, ``choice`` maps exclusive options to descriptions, and
    ``score`` lists level descriptions from lowest to highest.
    """

    question_id: str
    type: str
    instructions: str
    criteria: Mapping[str, str | None] | Sequence[str] | None = None
    label_id: str | None = None
    ontology_version: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.question_id, str) or not _QUESTION_ID.fullmatch(self.question_id):
            raise ValueError("question_id must be 1-100 ASCII letters, digits, '_', '.' or '-'")
        if self.type not in QUESTION_TYPES:
            raise ValueError(f"Question type must be one of {QUESTION_TYPES}")
        if not isinstance(self.instructions, str) or not self.instructions.strip():
            raise ValueError("Question instructions must be non-empty text")
        criteria = self.criteria
        if self.type == "noul":
            if criteria is not None and (
                not isinstance(criteria, Mapping)
                or not set(criteria) <= {"true", "false"}
                or not all(isinstance(text, str) for text in criteria.values())
            ):
                raise ValueError("noul criteria may only describe 'true' and 'false'")
        elif self.type == "choice":
            if (
                not isinstance(criteria, Mapping)
                or not 2 <= len(criteria) <= 255
                or not all(isinstance(key, str) and key.strip() for key in criteria)
                or not all(text is None or isinstance(text, str) for text in criteria.values())
            ):
                raise ValueError("choice criteria must map 2-255 options to a description or null")
        elif (
            not isinstance(criteria, (list, tuple))
            or not 2 <= len(criteria) <= 10
            or not all(isinstance(text, str) and text.strip() for text in criteria)
        ):
            raise ValueError("score criteria must list 2-10 level descriptions, lowest first")

    def payload(self) -> dict[str, Any]:
        body: dict[str, Any] = {"type": self.type, "instructions": self.instructions}
        if self.criteria is not None:
            body["criteria"] = dict(self.criteria) if isinstance(self.criteria, Mapping) else list(self.criteria)
        return body

    def definition_hash(self) -> str:
        # Option order can decide ties, so it is part of the definition.
        return _sha256(json.dumps(
            [self.question_id, self.label_id, self.ontology_version, self.payload()],
            ensure_ascii=False, separators=(",", ":"),
        ))


@dataclass(frozen=True)
class DecisionModelLimits:
    """Documented model limits. ``max_input_characters`` covers state plus one question."""

    max_questions: int = MAX_QUESTIONS_PER_REQUEST
    max_options: int = 255
    max_input_characters: int | None = None

    def __post_init__(self) -> None:
        if not 1 <= self.max_questions <= MAX_QUESTIONS_PER_REQUEST or self.max_options < 2:
            raise ValueError("Invalid decision model limits")
        if self.max_input_characters is not None and self.max_input_characters < 1:
            raise ValueError("max_input_characters must be positive")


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


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate key in JSON object")
    return value


def _reject_constant(value: str) -> Any:
    raise ValueError(f"non-finite number: {value}")


def _number(value: Any, low: float, high: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise InvalidResponseError(f"{name} must be a number in [{low}, {high}]")
    return float(value)


def _distribution(answer: dict[str, Any], keys: list[str], name: str) -> dict[str, float]:
    raw = answer.get("probabilities")
    if not isinstance(raw, dict) or set(raw) != set(keys):
        raise InvalidResponseError(f"{name} probabilities do not match the supplied criteria")
    probabilities = {key: _number(raw[key], 0.0, 1.0, f"{name} probability") for key in keys}
    if abs(sum(probabilities.values()) - 1.0) > _TOLERANCE:
        raise InvalidResponseError(f"{name} probabilities do not sum to 1")
    return probabilities


def _parse_answer(question: DecisionQuestion, answer: Any) -> dict[str, Any]:
    name = f"Answer {question.question_id!r}"
    if not isinstance(answer, dict) or answer.get("type") != question.type:
        raise InvalidResponseError(f"{name} does not have type {question.type!r}")
    result: dict[str, Any] = {
        "question_id": question.question_id,
        "label_id": question.label_id,
        "ontology_version": question.ontology_version,
        "question_hash": question.definition_hash(),
        "type": question.type,
        "calibrated": False,
    }
    if question.type == "noul":
        # Independent yes/no score; never normalized against other questions.
        return {**result, "yes_score": _number(answer.get("noul"), 0.0, 1.0, name)}

    # Entropy-based concentration of the answer, not a chance of being right.
    result["concentration"] = _number(answer.get("confidence"), 0.0, 1.0, f"{name} confidence")
    if question.type == "choice":
        probabilities = _distribution(answer, list(question.criteria), name)
        choice = answer.get("choice")
        if not isinstance(choice, str) or choice not in probabilities or probabilities[choice] < max(probabilities.values()) - _TOLERANCE:
            raise InvalidResponseError(f"{name} choice is not its most probable option")
        return {**result, "choice": choice, "option_scores": probabilities}

    levels = [str(index) for index in range(len(question.criteria))]
    probabilities = _distribution(answer, levels, name)
    top = len(levels) - 1
    expected = _number(answer.get("score"), 0.0, float(top), f"{name} score")
    if abs(sum(int(level) * value for level, value in probabilities.items()) - expected) > _TOLERANCE * max(top, 1):
        raise InvalidResponseError(f"{name} score does not match its level probabilities")
    return {**result, "expected_level": expected, "level_scores": probabilities}


def candidate_state(task: Mapping[str, Any]) -> dict[str, Any]:
    """Whitelist what a model may see: the texts and the visible metadata only."""
    texts = task.get("texts")
    if not isinstance(texts, list) or not texts:
        raise ValueError("Decision task requires at least one candidate-visible text")
    bodies = [item.get("text") if isinstance(item, dict) else None for item in texts]
    if not all(isinstance(body, str) and body.strip() for body in bodies):
        raise ValueError("Every candidate-visible text must be non-empty")
    state: dict[str, Any] = {"texts": bodies}
    if task.get("visible_metadata"):
        state["visible_metadata"] = task["visible_metadata"]
    return state


class OllamaDecisionAdapter:
    """Ask typed questions about one candidate-visible task."""

    def __init__(self, config: OllamaDecisionConfig):
        self.config = config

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
        try:
            text = raw.decode("utf-8")
            return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant), text
        except ValueError as exc:
            raise InvalidResponseError(f"Ollama returned invalid JSON: {exc}") from exc

    def verify_local_model(self) -> dict[str, Any]:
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

    def _batches(self, state: dict[str, Any], questions: list[DecisionQuestion]) -> list[list[DecisionQuestion]]:
        """Split in question order so equal inputs always give equal requests."""
        limits = self.config.effective_limits
        batches: list[list[DecisionQuestion]] = []
        for question in questions:
            if question.type != "noul" and len(question.criteria) > limits.max_options:
                raise InputTooLargeError(f"Question {question.question_id!r} has more than {limits.max_options} options")
            characters = len(json.dumps([state, question.payload()], ensure_ascii=False))
            if limits.max_input_characters is not None and characters > limits.max_input_characters:
                raise InputTooLargeError(
                    f"Question {question.question_id!r} with its text has {characters} characters; "
                    f"the model could truncate input above {limits.max_input_characters}"
                )
            if len(self._encode(state, [question])) > MAX_REQUEST_BYTES:
                raise InputTooLargeError(f"Question {question.question_id!r} exceeds the 64 KiB request limit")
            if (
                batches
                and len(batches[-1]) < limits.max_questions
                and len(self._encode(state, [*batches[-1], question])) <= MAX_REQUEST_BYTES
            ):
                batches[-1].append(question)
            else:
                batches.append([question])
        return batches

    def evaluate(self, task: Mapping[str, Any], questions: Sequence[DecisionQuestion]) -> dict[str, Any]:
        """Answer every question or raise; partial results are never returned."""
        questions = list(questions)
        if not questions or not all(isinstance(question, DecisionQuestion) for question in questions):
            raise ValueError("At least one DecisionQuestion is required")
        if len({question.question_id for question in questions}) != len(questions):
            raise ValueError("question_id values must be unique")
        state = candidate_state(task)
        batches = self._batches(state, questions)

        answers: list[dict[str, Any]] = []
        requests: list[dict[str, Any]] = []
        model: dict[str, Any] | None = None
        for batch in batches:
            # Recheck each time: a tag can be replaced while a run is in progress.
            current = self.verify_local_model()
            if model is not None and current != model:
                raise ModelUnavailableError("The installed model changed during evaluation")
            model = current
            body = self._encode(state, batch)
            started = time.monotonic()
            response, raw = self._request("POST", "/v1/systemone", body)
            latency = time.monotonic() - started
            received = response.get("answers") if isinstance(response, dict) else None
            if not isinstance(received, dict):
                raise InvalidResponseError("Ollama decision response has no answers object")
            if not isinstance(response.get("model"), str) or _full_name(response["model"]) != self.config.full_name:
                raise InvalidResponseError("Ollama answered with a different model")
            expected_ids = {question.question_id for question in batch}
            if set(received) != expected_ids:
                raise InvalidResponseError(
                    f"Answers do not match the questions; missing {sorted(expected_ids - set(received))}, "
                    f"unexpected {sorted(set(received) - expected_ids)}"
                )
            answers.extend(_parse_answer(question, received[question.question_id]) for question in batch)
            requests.append({
                "question_ids": [question.question_id for question in batch],
                "request_sha256": hashlib.sha256(body).hexdigest(),
                "response_sha256": _sha256(raw),
                "raw_response": raw,
                "usage": response.get("usage"),
                "latency_seconds": latency,
            })
        return {
            "task_id": task.get("task_id"),
            "model": model,
            "input_sha256": _sha256(_canonical(state)),
            "answers": answers,
            "requests": requests,
        }
