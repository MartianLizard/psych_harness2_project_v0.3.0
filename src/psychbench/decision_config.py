"""Load the local decision-pipeline configuration and build its adapters."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from .decision_calibration import load_calibration
from .decision_cascade import Cascade, CascadeSettings
from .decision_pipeline import EPISTEMIC_CATEGORIES, ROOT
from .local_model import LocalModelError
from .ollama_client import full_name
from .ollama_decisions import OllamaDecisionAdapter, OllamaDecisionConfig
from .ollama_embeddings import OllamaEmbeddingAdapter, OllamaEmbeddingConfig

# Architectures for experiments; retrieval is added to each when embedding.active is set.
ARCHITECTURES = {"primary": ("primary",), "two_models": ("primary", "secondary"), "cascade": ("primary", "secondary", "verifier")}
ROLES = ("primary", "secondary", "verifier")


@dataclass(frozen=True)
class DecisionConfig:
    data: dict[str, Any]
    content_sha256: str

    def decision_adapter(self, name: str) -> OllamaDecisionAdapter:
        entry = self.data["decision_models"][name]
        base = OllamaDecisionConfig(entry["model"], self.data["endpoint"], timeout_seconds=self.data["timeout_seconds"])
        limits = base.effective_limits
        return OllamaDecisionAdapter(replace(base, limits=replace(limits, max_questions=min(limits.max_questions, entry["max_questions"]))))

    def role(self, role: str) -> tuple[OllamaDecisionAdapter | None, str | None]:
        name = self.data["roles"][role]
        return (None, None) if name is None else (self.decision_adapter(name), self.data["decision_models"][name]["lineage"])

    def embedding_adapter(self, name: str | None = None) -> OllamaEmbeddingAdapter | None:
        settings = self.data["embedding"]
        name = name or settings["active"]
        if name is None:
            return None
        return OllamaEmbeddingAdapter(OllamaEmbeddingConfig(
            endpoint=self.data["endpoint"], timeout_seconds=self.data["timeout_seconds"], batch_size=settings["batch_size"],
            retries=settings["retries"], cache_path=settings["cache_path"], **self.data["embedding_models"][name],
        ))


def build_cascade(config: DecisionConfig, architecture: str | None = None) -> Cascade:
    """Without an architecture, use every configured role; a named one needs all of its roles."""
    names = ARCHITECTURES[architecture] if architecture else [role for role in ROLES if config.data["roles"][role] is not None]
    roles = {role: config.role(role) for role in names}
    missing = [role for role, (adapter, _) in roles.items() if adapter is None]
    if missing:
        raise ValueError(f"Architecture {architecture} needs these roles in the configuration: {missing}")
    data = config.data
    return Cascade(
        **{role: adapter for role, (adapter, _) in roles.items()},
        embedder=config.embedding_adapter(),
        lineages={role: lineage for role, (_, lineage) in roles.items()},
        settings=CascadeSettings(
            near_threshold_margin=data["routing"]["near_threshold_margin"],
            always_second_opinion=tuple(data["routing"]["always_second_opinion"]),
            **data["verification"], **data["retrieval"],
        ),
        calibration=load_calibration(data["calibration_path"]) if data["calibration_path"] else None,
    )


def _exact(value: Any, keys: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{name} must contain exactly: {sorted(keys)}")
    return value


def _unit(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a number in [0, 1]")


def load_decision_config(path: str | Path | None = None) -> DecisionConfig:
    raw = Path(path or ROOT / "configs" / "decision_pipeline.yaml").read_bytes()
    data = _exact(yaml.safe_load(raw), {
        "version", "endpoint", "timeout_seconds", "decision_models", "roles", "embedding_models", "embedding",
        "retrieval", "routing", "verification", "calibration_path",
    }, "Decision configuration")
    for name, entry in data["decision_models"].items():
        _exact(entry, {"model", "lineage", "max_questions"}, f"decision_models.{name}")
    for name, entry in data["embedding_models"].items():
        _exact(entry, {"model", "dimensions", "query_prefix", "document_prefix"}, f"embedding_models.{name}")
    _exact(data["roles"], set(ROLES), "roles")
    _exact(data["embedding"], {"active", "batch_size", "retries", "cache_path"}, "embedding")
    _exact(data["retrieval"], {"top_k", "minimum_similarity", "include_related"}, "retrieval")
    _exact(data["routing"], {"near_threshold_margin", "always_second_opinion"}, "routing")
    _exact(data["verification"], {"minimum_support", "maximum_problem"}, "verification")
    if isinstance(data["retrieval"]["top_k"], bool) or not isinstance(data["retrieval"]["top_k"], int) or data["retrieval"]["top_k"] < 1:
        raise ValueError("retrieval.top_k must be a positive whole number")
    if not isinstance(data["retrieval"]["include_related"], bool):
        raise ValueError("retrieval.include_related must be true or false")
    _unit(data["retrieval"]["minimum_similarity"], "retrieval.minimum_similarity")
    _unit(data["routing"]["near_threshold_margin"], "routing.near_threshold_margin")
    for key, value in data["verification"].items():
        _unit(value, f"verification.{key}")
    if not set(data["routing"]["always_second_opinion"]) <= set(EPISTEMIC_CATEGORIES):
        raise ValueError(f"routing.always_second_opinion may only list {EPISTEMIC_CATEGORIES}")
    used = [name for name in data["roles"].values() if name is not None]
    if data["roles"]["primary"] is None or not set(used) <= set(data["decision_models"]):
        raise ValueError("roles must name configured decision models, and primary is required")
    models = [full_name(data["decision_models"][name]["model"]) for name in used]
    if len(set(models)) != len(models):
        raise ValueError("Each role needs a different model; a model cannot check itself")
    if data["embedding"]["active"] is not None and data["embedding"]["active"] not in data["embedding_models"]:
        raise ValueError("embedding.active must name a configured embedding model")
    config = DecisionConfig(data, hashlib.sha256(raw).hexdigest())
    # Building every adapter rejects cloud names and non-loopback addresses early.
    for name in data["decision_models"]:
        config.decision_adapter(name)
    for name in data["embedding_models"]:
        config.embedding_adapter(name)
    return config


def check_models(config: DecisionConfig) -> dict[str, Any]:
    """Report which configured models are ready. Sends no text and downloads nothing."""
    adapters = {("decision", name): config.decision_adapter(name) for name in config.data["decision_models"]}
    adapters |= {("embedding", name): config.embedding_adapter(name) for name in config.data["embedding_models"]}
    models = []
    for (kind, name), adapter in adapters.items():
        entry = {"kind": kind, "name": name, "model": adapter.config.model, "roles": [role for role in ROLES if kind == "decision" and config.data["roles"][role] == name]}
        try:
            models.append({**entry, "ready": True, **adapter.identify_model()})
        except LocalModelError as exc:
            models.append({**entry, "ready": False, "problem": f"{type(exc).__name__}: {exc}"})
    return {"endpoint": config.data["endpoint"], "models": models}
