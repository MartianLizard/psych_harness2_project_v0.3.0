"""Offline split, ontology, annotation and evaluator primitives.

This module intentionally does no data downloads or model calls.  It provides
machine-checkable contracts for trusted local research workflows.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Any

import yaml

from .validation import PRED_SCHEMA, validate_prediction_for_task


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def validate_ontologies(project_root: str | Path | None = None) -> dict[str, Any]:
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    profile = yaml.safe_load((root / "data" / "profile_ontology.yaml").read_text(encoding="utf-8"))
    text = yaml.safe_load((root / "data" / "ontology.yaml").read_text(encoding="utf-8"))
    crosswalk = yaml.safe_load((root / "data" / "ontology_crosswalk.yaml").read_text(encoding="utf-8"))

    profile_dims = profile["dimensions"]
    text_dims = text["dimensions"]
    mappings = crosswalk["mappings"]
    missing = set(profile_dims) - set(mappings)
    if missing:
        raise ValueError(f"Profile dimensions missing from crosswalk: {sorted(missing)}")
    for profile_name, mapping in mappings.items():
        if profile_name not in profile_dims:
            raise ValueError(f"Crosswalk references unknown profile dimension: {profile_name}")
        candidate = mapping.get("candidate_text_dimension")
        if candidate is not None:
            if candidate not in text_dims:
                raise ValueError(f"Crosswalk references unknown text dimension: {candidate}")
        if mapping.get("score_b_eligible") is not False:
            raise ValueError(f"Crosswalk mapping must remain ineligible until research review: {profile_name}")
    return {"profile_dimensions": len(profile_dims), "text_dimensions": len(text_dims), "crosswalk_mappings": len(mappings)}


def make_person_split(run_dir: str | Path, seed_reference: str = "private-split-seed") -> dict[str, Any]:
    """Create a reproducible person-held-out manifest from a generated run.

    This is intentionally not a locked-test freeze.  It validates and separates
    all canonical person families and every paired task exposure.
    """
    run = Path(run_dir)
    manifest = json.loads((run / "generation_manifest.json").read_text(encoding="utf-8"))
    oracle = run / "oracle" / "oracle.sqlite"
    assignments: list[dict[str, str]] = []
    with sqlite3.connect(f"file:{oracle}?mode=ro", uri=True) as db:
        rows = db.execute("SELECT DISTINCT person_id FROM profiles").fetchall()
    persons = sorted(row[0] for row in rows)
    if not persons:
        raise ValueError("Cannot split a run with no private profiles")
    # Stable half/quarter partition: no Python-hash-randomization dependence.
    for index, person_id in enumerate(persons):
        bucket = int(hashlib.sha256(f"{seed_reference}:{person_id}".encode()).hexdigest()[:8], 16) % 10
        split = "train" if bucket < 7 else ("development" if bucket < 9 else "locked_test")
        assignments.append({"group_id": person_id, "split": split})
    return {
        "split_version": "person-held-out-1.0",
        "dataset_content_sha256": manifest["dataset_content_sha256"],
        "strategy": "person_held_out",
        "seed_reference": seed_reference,
        "assignments": assignments,
    }


_AUTHORING_LABEL_PATTERN = re.compile(
    r"\bsalience\b|\bprompted a state of\b|\b(?:concern|profile|state|response)[ _](?:theme|disclosure|tendency)\b",
    re.I,
)


def _nested_keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value).union(*(_nested_keys(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(_nested_keys(item) for item in value))
    return set()


def _internal_profile_tokens() -> set[str]:
    """Underscored ontology names and values, which natural text never contains."""
    path = Path(__file__).resolve().parents[2] / "data" / "profile_ontology.yaml"
    dimensions = yaml.safe_load(path.read_text(encoding="utf-8"))["dimensions"]
    tokens = set(dimensions)
    for definition in dimensions.values():
        tokens.update(definition["values"] if isinstance(definition, dict) else definition)
    return {token for token in tokens if isinstance(token, str) and "_" in token}


def leakage_audit(run_dir: str | Path) -> dict[str, Any]:
    """Machine-checkable negative audit for the generated candidate export."""
    run = Path(run_dir)
    tasks_dir = run / "candidate" / "tasks"
    forbidden = ("person_id", "case_family_id", "condition", "generator_version", "seed", "profile", "generation_intent")
    text_hashes: dict[str, list[str]] = defaultdict(list)
    task_ids: set[str] = set()
    findings: list[dict[str, Any]] = []
    internal_tokens = _internal_profile_tokens()
    for path in sorted(tasks_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        task_id = payload.get("task_id")
        if task_id in task_ids:
            findings.append({"severity": "error", "code": "duplicate_task_id", "detail": task_id})
        task_ids.add(task_id)
        payload_keys = _nested_keys(payload)
        for key in forbidden:
            if key in payload_keys:
                findings.append({"severity": "error", "code": "private_field_in_candidate", "detail": f"{task_id}:{key}"})
        # Opaque ID check: task and text IDs must not reveal canonical or generation info.
        if task_id and not re.match(r"^task_[a-f0-9]{32}$", task_id):
            findings.append({"severity": "error", "code": "non_opaque_task_id", "detail": f"{task_id}"})
        visible = payload.get("visible_metadata", {})
        for leaked in ("generator_version", "seed", "template_family_id", "profile", "generation_intent"):
            if leaked in visible:
                findings.append({
                    "severity": "error",
                    "code": "generation_metadata_in_visible",
                    "detail": f"{task_id}:{leaked}",
                })
        # Template fingerprint check: boilerplate sentence fragments reveal the generator family.
        for text in payload.get("texts", []):
            text_id = text.get("text_id", "")
            if text_id and not re.match(r"^text_[a-f0-9]{32}$", text_id):
                findings.append({"severity": "error", "code": "non_opaque_text_id", "detail": f"{task_id}:{text_id}"})
            body = text.get("text", "")
            label = _AUTHORING_LABEL_PATTERN.search(body)
            leaked_labels = [label.group(0)] if label else []
            leaked_labels += sorted(token for token in internal_tokens if token in body)
            for leaked_label in leaked_labels:
                findings.append({
                    "severity": "error",
                    "code": "authoring_label_in_text",
                    "detail": f"{task_id}:{text_id}:{leaked_label}",
                })
            for frag in ("I keep wondering whether the silence means", "I made a mistake and keep thinking", "I do not know what will happen"):
                if frag in body:
                    findings.append({
                        "severity": "warning",
                        "code": "template_fingerprint",
                        "detail": f"{task_id}:{text_id}:{frag[:30]}...",
                    })
        canonical = _canonical({k: payload[k] for k in ("schema_version", "task_type", "texts", "visible_metadata", "language", "instruction")})
        text_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        text_hashes[text_hash].append(task_id)
    for digest, ids in text_hashes.items():
        if len(ids) > 1:
            findings.append({"severity": "warning", "code": "candidate_payload_duplicate", "count": len(ids), "detail": digest})
    return {
        "run_id": json.loads((run / "generation_manifest.json").read_text(encoding="utf-8")).get("run_id"),
        "status": "failure" if any(f["severity"] == "error" for f in findings) else "passed",
        "finding_count": len(findings),
        "warning_count": sum(f["severity"] == "warning" for f in findings),
        "findings": findings,
    }


def validate_annotation_for_task(annotation: dict[str, Any], task: dict[str, Any]) -> None:
    """Validate an annotation without exposing or consulting hidden oracle data."""
    if annotation.get("track") not in {"text_grounded", "profile_realization", "blind_reader"}:
        raise ValueError("Unsupported annotation track")
    if annotation.get("task_id") != task.get("task_id"):
        raise ValueError("Annotation task_id does not match candidate task")
    texts = {text["text_id"]: text["text"] for text in task["texts"]}
    for claim_index, claim in enumerate(annotation.get("claims", [])):
        for span_index, span in enumerate(claim.get("evidence_spans", [])):
            text_id = span["text_id"]
            if text_id not in texts:
                raise ValueError(f"Annotation claim {claim_index} evidence span {span_index} references text outside the task")
            source = texts[text_id]
            start, end = span["start"], span["end"]
            if not (0 <= start < end <= len(source)):
                raise ValueError(f"Annotation claim {claim_index} span {span_index} is out of range")
            if source[start:end] != span["quote"]:
                raise ValueError(f"Annotation claim {claim_index} span {span_index} quote mismatch")


def freeze_predictions(run_dir: str | Path, prediction_files: Iterable[str | Path]) -> dict[str, Any]:
    """Validate and freeze prediction records against opaque task IDs.

    Raw records and normalized task bindings are kept separate.  Missing tasks
    remain visible by policy rather than disappearing from denominators.
    """
    run = Path(run_dir)
    tasks_dir = run / "candidate" / "tasks"
    tasks = {json.loads(path.read_text(encoding="utf-8"))["task_id"]:
             json.loads(path.read_text(encoding="utf-8")) for path in tasks_dir.glob("*.json")}
    predictions: dict[str, dict[str, Any]] = {}
    raw_hashes: dict[str, str] = {}
    parse_failures: list[str] = []
    for file_value in prediction_files:
        path = Path(file_value)
        raw = path.read_bytes()
        raw_hashes[str(path)] = hashlib.sha256(raw).hexdigest()
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception:
            parse_failures.append(str(path))
            continue
        task_id = obj.get("task_id")
        if task_id not in tasks:
            raise ValueError(f"Prediction references unknown task ID: {task_id}")
        if task_id in predictions:
            raise ValueError(f"Duplicate prediction task ID: {task_id}")
        validate_prediction_for_task(obj, tasks[task_id])
        predictions[task_id] = obj
    missing = sorted(set(tasks) - set(predictions))
    return {
        "scored": False,
        "predictions": predictions,
        "missing_task_ids": missing,
        "parse_failures": parse_failures,
        "raw_output_sha256": raw_hashes,
        "prediction_task_count": len(predictions),
        "candidate_task_count": len(tasks),
    }
