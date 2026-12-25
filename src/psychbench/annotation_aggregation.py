"""Confidence-aware hybrid annotation aggregation and review queue generation."""
from __future__ import annotations

import hashlib
import json
import random
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def claim_fingerprint(claim: dict[str, Any]) -> str:
    normalized = {
        "category": claim.get("category"),
        "claim": claim.get("claim"),
        "claim_type": claim.get("claim_type"),
        "speaker": claim.get("speaker") or claim.get("attribution", {}).get("speaker"),
        "target": claim.get("target") or claim.get("attribution", {}).get("target"),
        "temporal_scope": claim.get("temporal_scope"),
        "modality": claim.get("modality"),
    }
    return hashlib.sha256(_canonical(normalized).encode("utf-8")).hexdigest()


def aggregate_sources(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Preserve individual sources and represent disagreements explicitly."""
    records = list(records)
    if not records:
        raise ValueError("Aggregation requires at least one annotation source")

    task_ids = {record["task_id"] for record in records}
    if len(task_ids) != 1:
        raise ValueError("Cannot aggregate annotation sources across task IDs")

    source_claims: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        raw = record.get("raw_output", {})
        claims = raw.get("claims", []) if isinstance(raw, dict) else []
        source_claims.setdefault(record["source"], []).extend(claims)

    fingerprints: dict[str, set[str]] = {}
    for source, claims in source_claims.items():
        fingerprints[source] = {claim_fingerprint(claim) for claim in claims}

    all_fingerprints = set().union(*fingerprints.values()) if fingerprints else set()
    disagreements: list[dict[str, Any]] = []
    for fingerprint in sorted(all_fingerprints):
        supporters = sorted(source for source, values in fingerprints.items() if fingerprint in values)
        absent = sorted(source for source in fingerprints if fingerprint not in fingerprints[source])
        if absent:
            disagreements.append({"claim_fingerprint": fingerprint, "supporters": supporters, "absent_sources": absent})

    low_confidence = []
    unsupported = []
    for record in records:
        uncertainty = record.get("uncertainty", {})
        confidence = uncertainty.get("confidence")
        if confidence is not None and confidence < 0.6:
            low_confidence.append(record["annotation_id"])
        raw = record.get("raw_output", {})
        claims = raw.get("claims", []) if isinstance(raw, dict) else []
        for claim in claims:
            if claim.get("support_level") == "unsupported" or claim.get("claim_type") == "unsupported":
                unsupported.append(record["annotation_id"])

    return {
        "task_id": next(iter(task_ids)),
        "source_record_ids": [record["annotation_id"] for record in records],
        "source_types": sorted({record["source"] for record in records}),
        "disagreements": disagreements,
        "low_confidence_annotation_ids": sorted(set(low_confidence)),
        "unsupported_annotation_ids": sorted(set(unsupported)),
        "consensus": "none",
        "human_annotations_preserved": any(record["source"] == "human" for record in records),
    }


def make_review_item(task_id: str, reason: str, source_ids: Iterable[str], *, audit_sample: bool, status: str = "pending") -> dict[str, Any]:
    if reason not in {"source_disagreement", "low_confidence", "unsupported_claim", "ambiguous_interpretation", "unseen_case", "audit_sample"}:
        raise ValueError(f"Unsupported review reason: {reason}")
    item = {
        "queue_id": f"review-{uuid.uuid4().hex}",
        "task_id": task_id,
        "reason": reason,
        "source_annotation_ids": sorted(set(source_ids)),
        "audit_sample": audit_sample,
        "status": status,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    schema = json.loads((ROOT / "schemas" / "review_queue.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(item)
    return item


def build_review_queue(records: Iterable[dict[str, Any]], *, audit_fraction: float = 0.10, seed: int = 0) -> dict[str, Any]:
    """Create disagreement-driven queue plus a random agreed-case audit sample."""
    if not (0.0 <= audit_fraction <= 1.0):
        raise ValueError("audit_fraction must be in [0,1]")
    records = list(records)
    by_task: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_task.setdefault(record["task_id"], []).append(record)

    queue: list[dict[str, Any]] = []
    for task_id, task_records in sorted(by_task.items()):
        aggregate = aggregate_sources(task_records)
        if aggregate["disagreements"]:
            queue.append(make_review_item(task_id, "source_disagreement", aggregate["source_record_ids"], audit_sample=False))
        if aggregate["low_confidence_annotation_ids"]:
            queue.append(make_review_item(task_id, "low_confidence", aggregate["low_confidence_annotation_ids"], audit_sample=False))
        if aggregate["unsupported_annotation_ids"]:
            queue.append(make_review_item(task_id, "unsupported_claim", aggregate["unsupported_annotation_ids"], audit_sample=False))

    all_task_ids = sorted(by_task)
    rng = random.Random(seed)
    sample_count = int(len(all_task_ids) * audit_fraction)
    agreed_task_ids = [task_id for task_id, task_records in by_task.items() if not aggregate_sources(task_records)["disagreements"]]
    audit_ids = sorted(rng.sample(agreed_task_ids, k=min(sample_count, len(agreed_task_ids))))
    for task_id in audit_ids:
        queue.append(make_review_item(task_id, "audit_sample", [r["annotation_id"] for r in by_task[task_id]], audit_sample=True))

    return {"queue_count": len(queue), "audit_count": len(audit_ids), "items": queue}


def weak_supervision_assessment(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Report whether enough independent sources exist; do not add Snorkel by default."""
    records = list(records)
    independent_sources = sorted({record["source"] for record in records if record["source"] in {"deterministic_oracle", "llm_primary", "llm_verifier", "decision_model", "human"}})
    per_task: dict[str, set[str]] = {}
    for record in records:
        per_task.setdefault(record["task_id"], set()).add(record["source"])
    enough = len(independent_sources) >= 3 and sum(len(sources) >= 3 for sources in per_task.values()) >= 20
    return {
        "snorkel_recommended": enough,
        "independent_source_count": len(independent_sources),
        "independent_sources": independent_sources,
        "tasks_with_three_plus_sources": sum(len(sources) >= 3 for sources in per_task.values()),
        "reason": "Three independent labeling functions and 20+ sufficiently covered tasks are required before probabilistic aggregation" if enough else "Insufficient independent labeling functions or pilot coverage; preserve individual outputs and remain without probabilistic weak-supervision aggregation",
    }
