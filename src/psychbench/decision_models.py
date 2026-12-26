"""Provider-neutral typed decision questions, answer checks and batching.

Answers are raw model scores, never probabilities of being correct, and carry no
evidence quotes. Adapters never retry on their own and never fall back to
another endpoint or model.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .local_model import InvalidResponseError, LocalModelError, ModelUnavailableError

QUESTION_TYPES = ("noul", "choice", "score")
MAX_QUESTIONS_PER_REQUEST = 1000
_QUESTION_ID = re.compile(r"[A-Za-z0-9_.-]{1,100}")


class InputTooLargeError(LocalModelError, ValueError):
    """The input exceeds a limit and would be rejected or silently truncated."""


class ContentBlockedError(LocalModelError):
    """The provider's safety filter refused the input."""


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
    """Documented model limits.

    ``max_input_characters`` covers the state plus one question.
    ``max_request_characters`` covers the state plus all questions of a request.
    """

    max_questions: int = 64
    max_options: int = 255
    max_input_characters: int | None = None
    max_request_characters: int | None = None

    def __post_init__(self) -> None:
        if not 1 <= self.max_questions <= MAX_QUESTIONS_PER_REQUEST or self.max_options < 2:
            raise ValueError("Invalid decision model limits")
        if any(limit is not None and limit < 1 for limit in (self.max_input_characters, self.max_request_characters)):
            raise ValueError("Character limits must be positive")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate key in JSON object")
    return value


def _reject_constant(value: str) -> Any:
    raise ValueError(f"non-finite number: {value}")


def decode_json(raw: bytes) -> tuple[Any, str]:
    """Strict JSON: no duplicate keys and no NaN or infinity."""
    try:
        text = raw.decode("utf-8")
        return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant), text
    except ValueError as exc:
        raise InvalidResponseError(f"Decision model returned invalid JSON: {exc}") from exc


def _number(value: Any, low: float, high: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise InvalidResponseError(f"{name} must be a number in [{low}, {high}]")
    return float(value)


def _distribution(answer: dict[str, Any], keys: list[str], name: str, tolerance: float) -> dict[str, float]:
    raw = answer.get("probabilities")
    if not isinstance(raw, dict) or set(raw) != set(keys):
        raise InvalidResponseError(f"{name} probabilities do not match the supplied criteria")
    probabilities = {key: _number(raw[key], 0.0, 1.0, f"{name} probability") for key in keys}
    if abs(sum(probabilities.values()) - 1.0) > tolerance:
        raise InvalidResponseError(f"{name} probabilities do not sum to 1")
    return probabilities


def parse_answer(question: DecisionQuestion, answer: Any, tolerance: float) -> dict[str, Any]:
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

    # Defined differently by each provider and never a chance of being right.
    result["concentration"] = _number(answer.get("confidence"), 0.0, 1.0, f"{name} confidence")
    if question.type == "choice":
        probabilities = _distribution(answer, list(question.criteria), name, tolerance)
        choice = answer.get("choice")
        if not isinstance(choice, str) or choice not in probabilities or probabilities[choice] < max(probabilities.values()) - tolerance:
            raise InvalidResponseError(f"{name} choice is not its most probable option")
        return {**result, "choice": choice, "option_scores": probabilities}

    levels = [str(index) for index in range(len(question.criteria))]
    probabilities = _distribution(answer, levels, name, tolerance)
    top = len(levels) - 1
    expected = _number(answer.get("score"), 0.0, float(top), f"{name} score")
    if abs(sum(int(level) * value for level, value in probabilities.items()) - expected) > tolerance * max(top, 1):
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


class TypedDecisionAdapter(ABC):
    """Shared evaluation loop; subclasses provide identity, encoding and transport."""

    limits: DecisionModelLimits
    max_request_bytes: int
    # Allowed rounding error when checking that probabilities are consistent.
    tolerance: float = 0.01

    @abstractmethod
    def identify_model(self) -> dict[str, Any]:
        """Return the exact model identity, or raise before any text is sent."""

    @abstractmethod
    def _encode(self, state: dict[str, Any], questions: Sequence[DecisionQuestion]) -> bytes: ...

    @abstractmethod
    def _ask(self, body: bytes) -> tuple[Any, str]: ...

    def _check_response(self, response: dict[str, Any]) -> None:
        """Provider-specific response checks."""

    def _fits(self, state: dict[str, Any], questions: list[DecisionQuestion]) -> bool:
        limit = self.limits.max_request_characters
        if limit is not None and len(json.dumps([state, [q.payload() for q in questions]], ensure_ascii=False)) > limit:
            return False
        return len(self._encode(state, questions)) <= self.max_request_bytes

    def _batches(self, state: dict[str, Any], questions: list[DecisionQuestion]) -> list[list[DecisionQuestion]]:
        """Split in question order so equal inputs always give equal requests."""
        limits = self.limits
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
            if not self._fits(state, [question]):
                raise InputTooLargeError(f"Question {question.question_id!r} exceeds the request limit")
            if (
                batches
                and len(batches[-1]) < limits.max_questions
                and self._fits(state, [*batches[-1], question])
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
            current = self.identify_model()
            if model is not None and current != model:
                raise ModelUnavailableError("The installed model changed during evaluation")
            model = current
            body = self._encode(state, batch)
            started = time.monotonic()
            response, raw = self._ask(body)
            latency = time.monotonic() - started
            received = response.get("answers") if isinstance(response, dict) else None
            if not isinstance(received, dict):
                raise InvalidResponseError("Decision response has no answers object")
            self._check_response(response)
            expected_ids = {question.question_id for question in batch}
            if set(received) != expected_ids:
                raise InvalidResponseError(
                    f"Answers do not match the questions; missing {sorted(expected_ids - set(received))}, "
                    f"unexpected {sorted(set(received) - expected_ids)}"
                )
            answers.extend(parse_answer(question, received[question.question_id], self.tolerance) for question in batch)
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
