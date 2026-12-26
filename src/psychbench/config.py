"""Project configuration loading and fail-closed safety checks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .sampling import validate_sampling_design


@dataclass(frozen=True)
class ProjectConfig:
    generation: dict[str, Any]
    evaluation: dict[str, Any]
    safety: dict[str, Any]
    config_hashes: dict[str, str]


def _read_yaml(path: Path) -> tuple[dict[str, Any], str]:
    import hashlib

    raw = path.read_bytes()
    value = yaml.safe_load(raw) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {path}")
    return value, hashlib.sha256(raw).hexdigest()


def load_project_config(root: str | Path | None = None) -> ProjectConfig:
    """Load all runtime configurations and enforce the approved local-only policy."""
    project_root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    config_dir = project_root / "configs"
    generation, generation_hash = _read_yaml(config_dir / "generation.yaml")
    evaluation, evaluation_hash = _read_yaml(config_dir / "evaluation.yaml")
    safety, safety_hash = _read_yaml(config_dir / "safety.yaml")

    required_true = ("fail_closed", "require_explicit_user_approval_for_costs")
    required_false = (
        "public_inference_endpoint",
        "fine_tuning_enabled",
        "cloud_provisioning_enabled",
        "paid_model_calls_enabled",
        "third_party_dataset_download_enabled",
        "candidate_oracle_access",
        "candidate_network_access",
        "locked_test_feedback_to_recursive_improver",
    )
    for key in required_true:
        if safety.get(key) is not True:
            raise PermissionError(f"Safety setting {key!r} must be true; refusing to run.")
    for key in required_false:
        if safety.get(key) is not False:
            raise PermissionError(f"Safety setting {key!r} must be false; refusing to run.")
    if not isinstance(safety.get("gemini_synthetic_decisions_enabled"), bool):
        raise PermissionError("Safety setting 'gemini_synthetic_decisions_enabled' must be true or false; refusing to run.")
    if safety.get("intended_use") != "research_only":
        raise PermissionError("Only research_only use is permitted by the approved project configuration.")

    score_families = evaluation.get("score_families", {})
    score_a = score_families.get("A_text_grounded", {})
    score_b = score_families.get("B_profile_alignment", {})
    score_c = score_families.get("C_diagnostics", {})
    if score_a.get("primary") is not True or score_a.get("hidden_profile_access") is not False:
        raise PermissionError("Score A must remain primary and must not access hidden profiles")
    if score_b.get("primary") is not False or score_b.get("cannot_override_score_A") is not True:
        raise PermissionError("Score B must remain secondary and cannot override Score A")
    if score_c.get("aggregate_into_A_or_B") is not False:
        raise PermissionError("Score C diagnostics must remain separate from Score A and B")

    if generation.get("mode") != "deterministic_smoke_test":
        raise ValueError("Only deterministic_smoke_test generation mode is implemented in this release")

    conditions = generation.get("metadata_conditions")
    if not isinstance(conditions, list) or not conditions:
        raise ValueError("generation.metadata_conditions must be a non-empty list")
    allowed = {"text_only", "minimal", "contextual", "incomplete", "noisy", "misleading"}
    if len(set(conditions)) != len(conditions) or not set(conditions).issubset(allowed):
        raise ValueError("generation.metadata_conditions contains duplicates or unsupported conditions")

    if "sampling_design" not in generation:
        raise ValueError("generation.sampling_design is required for constrained stratified sampling")
    validate_sampling_design(generation["sampling_design"])

    return ProjectConfig(
        generation=generation,
        evaluation=evaluation,
        safety=safety,
        config_hashes={
            "generation": generation_hash,
            "evaluation": evaluation_hash,
            "safety": safety_hash,
        },
    )
