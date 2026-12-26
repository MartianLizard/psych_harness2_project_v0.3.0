"""Typed decision questions for a local Ollama server (``POST /v1/systemone``).

A loopback address alone does not keep text local: Ollama can forward requests
for cloud models. Before any text is sent, the adapter therefore asks the server
for its model list and refuses models that are remote, missing or unverifiable.

Answers are raw model scores, never calibrated probabilities of correctness, and
the endpoint returns no evidence quotes. The adapter never downloads a model,
never falls back to a chat completion and never retries on its own.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Sequence

from .decision_models import (
    DecisionModelLimits,
    DecisionQuestion,
    InputTooLargeError,
    TypedDecisionAdapter,
)
from .local_model import InvalidResponseError
from .ollama_client import RemoteModelError, full_name, identify, request_json, validate_connection

__all__ = [
    "DecisionModelLimits", "DecisionQuestion", "InputTooLargeError", "KNOWN_LIMITS",
    "OllamaDecisionAdapter", "OllamaDecisionConfig", "RemoteModelError",
]

MAX_QUESTIONS_PER_REQUEST = 64
MAX_REQUEST_BYTES = 64 * 1024


# Laya's model page documents 2-26 options and a 512-token budget per question,
# beyond which the state is truncated. 1500 characters is a cautious estimate for
# English text (about 3 characters per token), not an exact token count.
# Tev1's page describes a context of about 2,000 tokens shared by all questions.
KNOWN_LIMITS = {
    "laya": DecisionModelLimits(max_options=26, max_input_characters=1500),
    "tev1": DecisionModelLimits(max_request_characters=4500),
}


@dataclass(frozen=True)
class OllamaDecisionConfig:
    model: str
    endpoint: str = "http://127.0.0.1:11434"
    expected_digest: str | None = None
    timeout_seconds: float = 60.0
    limits: DecisionModelLimits | None = None

    def __post_init__(self) -> None:
        validate_connection(self.model, self.endpoint, self.timeout_seconds)
        if self.limits is not None and self.limits.max_questions > MAX_QUESTIONS_PER_REQUEST:
            raise ValueError(f"Ollama accepts at most {MAX_QUESTIONS_PER_REQUEST} questions per request")

    @property
    def full_name(self) -> str:
        return full_name(self.model)

    @property
    def effective_limits(self) -> DecisionModelLimits:
        if self.limits is not None:
            return self.limits
        return KNOWN_LIMITS.get(self.full_name.rsplit(":", 1)[0], DecisionModelLimits())


class OllamaDecisionAdapter(TypedDecisionAdapter):
    """Ask typed questions about one candidate-visible task."""

    max_request_bytes = MAX_REQUEST_BYTES

    def __init__(self, config: OllamaDecisionConfig):
        self.config = config
        self.limits = config.effective_limits

    def identify_model(self) -> dict[str, Any]:
        config = self.config
        return identify(config.endpoint, config.timeout_seconds, config.model, "decision", config.expected_digest)

    def _encode(self, state: dict[str, Any], questions: Sequence[DecisionQuestion]) -> bytes:
        return json.dumps({
            "model": self.config.full_name,
            "state": state,
            "questions": {question.question_id: question.payload() for question in questions},
        }, ensure_ascii=False).encode("utf-8")

    def _ask(self, body: bytes) -> tuple[Any, str]:
        return request_json(self.config.endpoint, self.config.timeout_seconds, "POST", "/v1/systemone", body)

    def _check_response(self, response: dict[str, Any]) -> None:
        answered = response.get("model")
        if not isinstance(answered, str) or full_name(answered) != self.config.full_name:
            raise InvalidResponseError("Ollama answered with a different model")
