"""Offline constrained stratified sampling primitives.

Deterministic, local-only helpers that allocate exact marginal quotas from a
versioned sampling design and report realized coverage.  Quotas and sampling
probabilities are recorded privately in a run's oracle database; they are never
written into candidate task payloads.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

SUPPORTED_COUNTERFACTUAL_FAMILY_TYPES = (
    "same_profile_different_wording",
    "different_profile_similar_wording",
    "same_text_different_profile",
    "same_scenario_different_profile",
    "same_profile_different_state",
    "same_profile_different_scenario",
)


def _tie_key(seed: int, axis: str, value: Any) -> str:
    return hashlib.sha256(f"{seed}:{axis}:{value!r}".encode("utf-8")).hexdigest()


def validate_sampling_design(design: Any) -> dict[str, Any]:
    """Validate a versioned sampling design with explicit target proportions."""
    if not isinstance(design, dict):
        raise ValueError("generation.sampling_design must be a mapping")
    version = design.get("version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("sampling_design.version must be a non-empty string")
    for block_name in ("axes", "text_axes"):
        block = design.get(block_name, {})
        if not isinstance(block, dict):
            raise ValueError(f"sampling_design.{block_name} must be a mapping")
        for axis, weights in block.items():
            if not isinstance(axis, str) or not axis:
                raise ValueError("sampling axes must have non-empty string names")
            if not isinstance(weights, dict) or not weights:
                raise ValueError(f"sampling_design.{block_name}.{axis} must be a non-empty mapping")
            for value, weight in weights.items():
                if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                    raise ValueError(f"Quota for {axis}={value!r} must be numeric")
                if weight <= 0:
                    raise ValueError(f"Quota for {axis}={value!r} must be positive")
            total = sum(float(weight) for weight in weights.values())
            if abs(total - 1.0) > 1e-6:
                raise ValueError(
                    f"Target proportions for {block_name}.{axis} must sum to 1.0, got {total}"
                )
    if not design.get("axes"):
        raise ValueError("sampling_design.axes must define at least one sampling axis")
    counterfactuals = design.get("counterfactual_families")
    if counterfactuals is not None:
        if not isinstance(counterfactuals, dict) or not counterfactuals:
            raise ValueError("sampling_design.counterfactual_families must be a non-empty mapping")
        for family_type, spec in counterfactuals.items():
            if not isinstance(family_type, str) or not family_type:
                raise ValueError("Counterfactual family types must be non-empty strings")
            if family_type not in SUPPORTED_COUNTERFACTUAL_FAMILY_TYPES:
                raise ValueError(
                    f"Unsupported counterfactual family type {family_type!r}; expected one of "
                    f"{list(SUPPORTED_COUNTERFACTUAL_FAMILY_TYPES)}"
                )
            if not isinstance(spec, dict):
                raise ValueError(f"Counterfactual spec for {family_type} must be a mapping")
            enabled = spec.get("enabled", False)
            if not isinstance(enabled, bool):
                raise ValueError(f"Counterfactual enabled flag for {family_type} must be boolean")
            quota = spec.get("quota", 0)
            if isinstance(quota, bool) or not isinstance(quota, int) or quota < 0:
                raise ValueError(f"Counterfactual quota for {family_type} must be a non-negative integer")
            probability = spec.get("sampling_probability", 0.0)
            if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not 0 <= probability <= 1:
                raise ValueError(f"Counterfactual sampling probability for {family_type} must be in [0, 1]")
    return design


def apportion_counts(
    total: int, weights: dict[Any, float], seed: int, axis: str
) -> dict[Any, int]:
    """Allocate ``total`` units across weighted values using largest remainder.

    Ties are broken deterministically by a seed-selected hash, so a fixed seed,
    axis and total always produce the same exact counts.
    """
    if total < 0:
        raise ValueError("total must be non-negative")
    raw = {value: total * float(weight) for value, weight in weights.items()}
    counts = {value: int(raw[value]) for value in weights}
    remaining = total - sum(counts.values())
    order = sorted(
        weights.keys(),
        key=lambda value: (-(raw[value] - counts[value]), _tie_key(seed, axis, value)),
    )
    for value in order[:remaining]:
        counts[value] += 1
    return counts


def build_schedule(
    total: int, axis: str, weights: dict[Any, float], seed: int
) -> tuple[list[Any], dict[Any, int]]:
    """Return a deterministic shuffled schedule with exact marginal counts."""
    counts = apportion_counts(total, weights, seed, axis)
    items: list[Any] = []
    for value, count in counts.items():
        items.extend([value] * count)
    indexed = list(enumerate(items))
    indexed.sort(
        key=lambda pair: hashlib.sha256(
            f"{seed}:schedule:{axis}:{pair[0]}".encode("utf-8")
        ).digest()
    )
    return [value for _, value in indexed], counts


def sample_profile_dimensions(
    seed: int, people: int, axes: dict[str, dict[Any, float]]
) -> tuple[list[dict[str, Any]], dict[str, dict[Any, int]]]:
    """Build per-person sampled dimensions with exact marginal quotas."""
    schedules: dict[str, list[Any]] = {}
    target_counts: dict[str, dict[Any, int]] = {}
    for axis, weights in axes.items():
        schedules[axis], target_counts[axis] = build_schedule(people, axis, weights, seed)
    dimensions = [
        {axis: schedules[axis][person_index] for axis in axes}
        for person_index in range(people)
    ]
    return dimensions, target_counts


def sample_text_attributes(
    seed: int, total_texts: int, text_axes: dict[str, dict[Any, float]] | None
) -> list[dict[str, Any]]:
    """Build per-text attribute assignments with exact marginal quotas."""
    if not text_axes:
        return [{} for _ in range(total_texts)]
    schedules: dict[str, list[Any]] = {}
    for axis, weights in text_axes.items():
        schedules[axis], _ = build_schedule(total_texts, "text:" + axis, weights, seed)
    return [
        {axis: schedules[axis][index] for axis in text_axes}
        for index in range(total_texts)
    ]


def axis_coverage(
    realized_values: list[Any],
    weights: dict[Any, float],
    seed: int,
    axis: str,
    seed_axis: str | None = None,
) -> dict[str, Any]:
    """Compare realized counts with exact apportioned target counts."""
    total = len(realized_values)
    targets = apportion_counts(total, weights, seed, seed_axis or axis)
    realized = Counter(realized_values)
    rows = []
    matched = True
    for value in weights:
        target_count = targets[value]
        realized_count = realized.get(value, 0)
        if target_count != realized_count:
            matched = False
        rows.append({
            "value": value,
            "target_proportion": float(weights[value]),
            "target_count": target_count,
            "realized_count": realized_count,
        })
    unexpected = sorted(
        (value, count)
        for value, count in realized.items()
        if value not in weights
    )
    if unexpected:
        matched = False
    return {
        "axis": axis,
        "total": total,
        "matched": matched,
        "rows": rows,
        "unexpected": [
            {"value": value, "realized_count": count} for value, count in unexpected
        ],
    }


def build_coverage_report(
    seed: int,
    design: dict[str, Any],
    profile_rows: list[dict[str, Any]],
    text_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a private coverage report for profile and text sampling axes."""
    profile_axes = design.get("axes", {})
    text_axes = design.get("text_axes", {})
    profile_reports = [
        axis_coverage(
            [row.get(axis) for row in profile_rows], weights, seed, axis
        )
        for axis, weights in profile_axes.items()
    ]
    text_reports = [
        axis_coverage(
            [row.get(axis) for row in text_rows],
            weights,
            seed,
            axis,
            seed_axis="text:" + axis,
        )
        for axis, weights in text_axes.items()
    ]
    matched = all(report["matched"] for report in profile_reports + text_reports)
    return {
        "sampling_design_version": design.get("version"),
        "matched": matched,
        "profile_axis_count": len(profile_rows),
        "text_count": len(text_rows),
        "profile_axes": profile_reports,
        "text_axes": text_reports,
    }


def build_counterfactual_coverage(
    design: dict[str, Any], realized_counts: dict[str, int]
) -> dict[str, Any]:
    """Report realized counterfactual family counts against configured quotas.

    Disabled family types are reported for auditability but have an effective
    target of zero.  Enabled types keep their configured target quota even when
    the realized count falls short; shortfalls are never silently relaxed.
    """
    rows: list[dict[str, Any]] = []
    matched = True
    for family_type, spec in design.get("counterfactual_families", {}).items():
        enabled = bool(spec.get("enabled", False))
        configured_quota = int(spec.get("quota", 0))
        target_quota = configured_quota if enabled else 0
        realized_count = int(realized_counts.get(family_type, 0))
        shortfall = max(0, target_quota - realized_count)
        row_matched = realized_count == target_quota
        if enabled and not row_matched:
            matched = False
        rows.append({
            "family_type": family_type,
            "enabled": enabled,
            "configured_quota": configured_quota,
            "target_quota": target_quota,
            "realized_count": realized_count,
            "shortfall": shortfall,
            "sampling_probability": float(spec.get("sampling_probability", 0.0)),
            "matched": row_matched,
        })
    return {
        "sampling_design_version": design.get("version"),
        "matched": matched,
        "rows": rows,
    }


def load_sampling_coverage(run_dir: str | Path) -> dict[str, Any]:
    """Load the privately stored coverage report from a generated run."""
    oracle_path = Path(run_dir) / "oracle" / "oracle.sqlite"
    with sqlite3.connect(f"file:{oracle_path}?mode=ro", uri=True) as db:
        row = db.execute(
            "SELECT report_json FROM sampling_coverage ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
    if row is None:
        raise ValueError("Run has no stored sampling coverage report")
    return json.loads(row[0])


def load_sampling_design(run_dir: str | Path) -> dict[str, Any]:
    """Load the privately stored sampling design from a generated run."""
    oracle_path = Path(run_dir) / "oracle" / "oracle.sqlite"
    with sqlite3.connect(f"file:{oracle_path}?mode=ro", uri=True) as db:
        row = db.execute(
            "SELECT design_json FROM sampling_design ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
    if row is None:
        raise ValueError("Run has no stored sampling design")
    return json.loads(row[0])


def query_counterfactual_family(run_dir: str | Path, family_id: str) -> dict[str, Any]:
    """Query a private counterfactual family, its members and linked tasks."""
    oracle_path = Path(run_dir) / "oracle" / "oracle.sqlite"
    with sqlite3.connect(f"file:{oracle_path}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='counterfactual_families'"
        ).fetchone() is None:
            raise ValueError(
                "This run has no counterfactual families; their generation is not implemented yet"
            )
        family = db.execute(
            "SELECT * FROM counterfactual_families WHERE family_id=?", (family_id,)
        ).fetchone()
        if family is None:
            raise KeyError(f"Unknown counterfactual family: {family_id}")
        members = [
            dict(row)
            for row in db.execute(
                "SELECT * FROM counterfactual_members WHERE family_id=? ORDER BY member_index",
                (family_id,),
            )
        ]
        tasks = [
            dict(row)
            for row in db.execute(
                "SELECT l.task_id, l.condition, l.task_type, l.person_id, l.canonical_text_ids_json, "
                "t.member_index FROM counterfactual_task_members t "
                "JOIN task_linkage l ON l.task_id=t.task_id WHERE t.family_id=? "
                "ORDER BY t.member_index, l.condition",
                (family_id,),
            )
        ]
    return {
        "family_id": family["family_id"],
        "family_type": family["family_type"],
        "configured_quota": family["configured_quota"],
        "sampling_probability": family["sampling_probability"],
        "selected": bool(family["selected"]),
        "member_count": family["member_count"],
        "variation_metadata": json.loads(family["variation_json"]),
        "members": [
            {
                **{
                    key: row[key]
                    for key in (
                        "family_id", "member_index", "role", "person_id", "text_id", "variation_json"
                    )
                },
                "variation": json.loads(row["variation_json"]),
            }
            for row in members
        ],
        "tasks": [
            {
                **row,
                "canonical_text_ids": json.loads(row.pop("canonical_text_ids_json")),
            }
            for row in tasks
        ],
    }
