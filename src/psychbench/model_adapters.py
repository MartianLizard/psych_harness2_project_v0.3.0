"""Optional closed-choice and local semantic-model adapter contracts.

No hosted or paid implementation is included.  Named model integrations such
as Jev, Nimble, Rizzo, Laya, Kev and SemIf remain externally unidentified and
must be configured only by exact local model IDs supplied by the operator.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any, Iterable


@dataclass(frozen=True)
class ModelConfig:
    enabled: bool
    model_id: str
    model_version: str
    task_family: str
    provider: str = "local"
    network_allowed: bool = False
    calibrated: bool = False

    def __post_init__(self) -> None:
        if self.network_allowed:
            raise PermissionError("Hosted/network model adapters are disabled by this implementation")
        if self.provider != "local":
            raise PermissionError("Only local model inference is permitted")


class AnnotationModelAdapter(ABC):
    @abstractmethod
    def annotate(self, task: dict[str, Any], config: ModelConfig) -> dict[str, Any]:
        """Return machine-readable candidate-visible annotation output."""

    @abstractmethod
    def verify(self, task: dict[str, Any], annotation: dict[str, Any], config: ModelConfig) -> dict[str, Any]:
        """Run a separate semantic verification pass on candidate-visible input."""


class DecisionModelAdapter(ABC):
    @abstractmethod
    def classify(self, task: dict[str, Any], choices: list[str], config: ModelConfig) -> dict[str, Any]:
        """Return a closed-choice result; not a substitute for semantic annotation."""


class DeterministicFixtureAdapter(AnnotationModelAdapter, DecisionModelAdapter):
    """Offline test adapter for pipeline structure and reproducible fixtures."""

    def annotate(self, task: dict[str, Any], config: ModelConfig) -> dict[str, Any]:
        if not config.enabled:
            return {"claims": [], "abstained": True, "reason": "adapter_disabled"}
        claims = []
        text = " ".join(item["text"] for item in task["texts"])
        for needle, category, claim_text in (
            ("worried", "expressed_affect", "The speaker expresses worry."),
            ("uncertain", "appraisal_styles", "The speaker expresses uncertainty."),
            ("not afraid", "concern_themes", "The speaker explicitly negates fear."),
        ):
            start = text.find(needle)
            if start >= 0:
                end = start + len(needle)
                text_id = next(item["text_id"] for item in task["texts"] if text.find(needle) >= 0)
                claims.append({
                    "category": category,
                    "claim": claim_text,
                    "claim_type": "explicit",
                    "evidence_spans": [{"text_id": text_id, "start": start, "end": end, "quote": text[start:end]}],
                    "modality": "negative" if needle == "not afraid" else "asserted",
                    "temporal_scope": "current_event",
                    "confidence": 0.5,
                })
        return {"claims": claims, "abstained": not claims, "reason": None if claims else "insufficient_evidence"}

    def verify(self, task: dict[str, Any], annotation: dict[str, Any], config: ModelConfig) -> dict[str, Any]:
        if not config.enabled:
            return {"verified": False, "errors": ["adapter_disabled"]}
        texts = {item["text_id"]: item["text"] for item in task["texts"]}
        errors: list[str] = []
        for claim_index, claim in enumerate(annotation.get("claims", [])):
            for span_index, span in enumerate(claim.get("evidence_spans", [])):
                source = texts.get(span["text_id"])
                if source is None:
                    errors.append(f"claim {claim_index} span {span_index}: unknown text_id")
                    continue
                start, end = span["start"], span["end"]
                if not (0 <= start < end <= len(source)):
                    errors.append(f"claim {claim_index} span {span_index}: out of range")
                elif source[start:end] != span["quote"]:
                    errors.append(f"claim {claim_index} span {span_index}: quote mismatch")
        return {"verified": not errors, "errors": errors}

    def classify(self, task: dict[str, Any], choices: list[str], config: ModelConfig) -> dict[str, Any]:
        if not choices:
            raise ValueError("Closed-choice classification requires choices")
        if not config.enabled:
            return {"choice": None, "abstained": True, "calibrated": False}
        text = " ".join(item["text"] for item in task["texts"]).lower()
        matched = [choice for choice in choices if choice.lower() in text]
        choice = matched[0] if len(matched) == 1 else None
        return {"choice": choice, "abstained": choice is None, "calibrated": False}


class OptionalNamedDecisionAdapter:
    """Placeholder registry for operator-defined exact local model identities."""

    _registry = {
        "jev": None,
        "nimble": None,
        "rizzo_flow": None,
        "laya": None,
        "kev": None,
        "semif": None,
    }

    @classmethod
    def config(cls, name: str, model_version: str, task_family: str) -> ModelConfig:
        normalized = name.lower().replace("-", "_").replace(" ", "_")
        if normalized not in cls._registry:
            raise ValueError(f"Unknown optional decision model name: {name}")
        if cls._registry[normalized] is not None:
            raise ValueError("Named model already has an implementation; exact adapter use is required")
        raise ValueError(
            f"{name} is unresolved; provide an exact local model ID and implementation before enabling it"
        )
