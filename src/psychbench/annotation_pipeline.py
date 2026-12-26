"""Evidence-first hybrid annotation pipeline primitives.

Stages implemented incrementally:
1. deterministic oracle-derived annotations (private)
2. source-preserving annotation records
3. deterministic verification of candidate-visible machine/human records

LLM calls and hosted/paid integrations are intentionally not implemented here.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid

import yaml
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from jsonschema import Draft202012Validator

from .pipeline import validate_annotation_for_task

ROOT = Path(__file__).resolve().parents[2]


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def input_text_hash(task: dict[str, Any]) -> str:
    payload = {"task_id": task["task_id"], "texts": task["texts"], "visible_metadata": task.get("visible_metadata", {})}
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def make_annotation_record(
    *,
    task_id: str,
    target: str,
    source: str,
    source_version: str,
    input_text_hash_value: str,
    raw_output: Any,
    validation_status: str = "valid",
    validation_errors: Iterable[str] = (),
    ontology_valid: bool = True,
    uncertainty_status: str = "explicit",
    confidence: float | None = None,
    calibrated: bool = False,
    prompt_or_rule_hash: str | None = None,
    model_id: str | None = None,
    model_version: str | None = None,
    reviewed: bool = False,
    verified: bool = False,
) -> dict[str, Any]:
    if confidence is not None and not (0.0 <= confidence <= 1.0):
        raise ValueError("Confidence must be in [0,1]; it is not assumed calibrated")
    record = {
        "annotation_id": f"ann-{uuid.uuid4().hex}",
        "task_id": task_id,
        "target": target,
        "source": source,
        "source_version": source_version,
        "schema_version": "1.0",
        "input_text_hash": input_text_hash_value,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "raw_output": raw_output,
        "validation": {
            "status": validation_status,
            "errors": list(validation_errors),
            "ontology_valid": ontology_valid,
        },
        "uncertainty": {
            "status": uncertainty_status,
            "confidence": confidence,
            "calibrated": calibrated,
        },
        "provenance": {
            "prompt_or_rule_hash": prompt_or_rule_hash,
            "model_id": model_id,
            "model_version": model_version,
            "reviewed": reviewed,
            "verified": verified,
        },
    }
    schema = json.loads((ROOT / "schemas" / "annotation_run.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(record)
    return record


def append_annotation(path: str | Path, record: dict[str, Any]) -> None:
    """Append an immutable JSONL annotation record; never overwrite history."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as stream:
        stream.write(_canonical(record) + "\n")


def deterministic_oracle_annotations(run_dir: str | Path) -> dict[str, Any]:
    """Create private oracle-derived annotations only.

    The records are for intended characteristics and structurally known metadata.
    They are never text-grounded Score A gold and never copied to candidate tasks.
    """
    run = Path(run_dir)
    oracle = run / "oracle" / "oracle.sqlite"
    generation = run / "private" / "generation.sqlite"
    if not oracle.is_file() or not generation.is_file():
        raise ValueError("Oracle and generation stores are required")

    records: list[dict[str, Any]] = []
    with sqlite3.connect(f"file:{oracle}?mode=ro", uri=True) as db:
        linkage = db.execute(
            "SELECT task_id, canonical_task_id, case_family_id, person_id, condition, task_type, canonical_text_ids_json FROM task_linkage"
        ).fetchall()
        for task_id, canonical_task_id, family_id, person_id, condition, task_type, canonical_ids_json in linkage:
            profile_row = db.execute("SELECT profile_json FROM profiles WHERE person_id=?", (person_id,)).fetchone()
            profile = json.loads(profile_row[0]) if profile_row else {}
            audit_row = db.execute("SELECT true_metadata_json, transformation_audit_json FROM metadata_audit WHERE task_id=?", (task_id,)).fetchone()
            true_metadata = json.loads(audit_row[0]) if audit_row else {}
            audit = json.loads(audit_row[1]) if audit_row else {}
            canonical_ids = json.loads(canonical_ids_json)
            raw = {
                "target_type": "oracle_intent",
                "canonical_task_id": canonical_task_id,
                "case_family_id": family_id,
                "intended_profile": profile.get("dimensions", {}),
                "metadata_condition": condition,
                "true_metadata": true_metadata,
                "transformation_audit": audit,
                "canonical_text_ids": canonical_ids,
                "temporal_relationship": {
                    "explicit_sequence": task_type == "longitudinal",
                    "text_count": len(canonical_ids),
                },
            }
            task_hash = hashlib.sha256(_canonical(raw).encode("utf-8")).hexdigest()
            record = make_annotation_record(
                task_id=task_id,
                target="oracle_intent",
                source="deterministic_oracle",
                source_version="oracle-deterministic-1.0",
                input_text_hash_value=task_hash,
                raw_output=raw,
                uncertainty_status="explicit",
                prompt_or_rule_hash=hashlib.sha256(b"oracle-authoritative-generator-fields-v1").hexdigest(),
                reviewed=False,
                verified=True,
            )
            records.append(record)

    oracle_store = run / "oracle" / "annotations.jsonl"
    for record in records:
        append_annotation(oracle_store, record)
    return {"record_count": len(records), "private_store": str(oracle_store), "candidate_export": False}


def deterministic_verify_annotation(task: dict[str, Any], annotation: dict[str, Any]) -> dict[str, Any]:
    """Verify evidence spans and required fields; does not receive oracle data."""
    errors: list[str] = []
    ontology_valid = True
    if annotation.get("source") not in {"llm_primary", "llm_verifier", "decision_model", "human"}:
        errors.append("Unsupported annotation source")
    raw_output = annotation.get("raw_output")
    raw_claims = raw_output.get("claims") if isinstance(raw_output, dict) else None
    if not isinstance(raw_claims, list) or any(not isinstance(claim, dict) for claim in raw_claims):
        errors.append("Missing or malformed claims array")
        raw_claims = []
    try:
        # Source records keep claims in raw_output and name their track in target.
        validate_annotation_for_task({
            "task_id": annotation.get("task_id", task["task_id"]),
            "track": annotation.get("track") or annotation.get("target") or "text_grounded",
            "claims": raw_claims,
        }, task)
    except (ValueError, KeyError, TypeError) as exc:
        errors.append(f"Evidence validation failed: {exc}")

    ontology = yaml.safe_load((ROOT / "data" / "ontology.yaml").read_text(encoding="utf-8"))
    known_categories = set(ontology["dimensions"])
    for claim_index, claim in enumerate(raw_claims):
        if claim.get("category") not in known_categories:
            ontology_valid = False
            errors.append(f"Claim {claim_index} has unknown ontology category")
        for field in ("claim", "claim_type", "evidence_spans"):
            if field not in claim:
                errors.append(f"Claim {claim_index} missing {field}")

    status = "invalid" if errors else "valid"
    return make_annotation_record(
        task_id=task["task_id"],
        target="machine_verified",
        source="llm_verifier",
        source_version="deterministic-verifier-1.1",
        input_text_hash_value=input_text_hash(task),
        raw_output={"verified_claims": raw_claims, "errors": errors},
        validation_status=status,
        validation_errors=errors,
        ontology_valid=ontology_valid,
        uncertainty_status="insufficient_evidence" if errors else "explicit",
        prompt_or_rule_hash=hashlib.sha256(b"deterministic-evidence-verification-v2").hexdigest(),
        verified=True,
    )
