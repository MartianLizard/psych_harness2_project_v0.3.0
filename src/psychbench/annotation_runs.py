"""Operational primary/verifier batch execution for local llama.cpp models."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Iterable

from .annotation_database import AnnotationDatabase
from .local_model import LlamaCppAdapter, LocalModelConfig, LocalModelError


def _task_prompt(stage: str) -> str:
    if stage == "verify":
        return (
            "Verify the proposed annotation using only candidate-visible text and the proposed claims. "
            "Return JSON with verification_status, claim_result, issues, explanation, relevant_evidence, "
            "confidence, verifier_model, prompt_version and abstained. Do not modify or infer oracle data."
        )
    return (
        "Annotate only the candidate-visible text and metadata. Extract atomic claims, evidence spans, "
        "attribution, negation, modality and temporal scope. Abstain when evidence is insufficient."
    )


def run_local_batch(
    database_path: str | Path,
    tasks: Iterable[dict[str, Any]],
    *,
    stage: str,
    primary_config: LocalModelConfig | None,
    verifier_config: LocalModelConfig | None = None,
    retries: int = 1,
) -> dict[str, Any]:
    if stage not in {"primary", "verify"}:
        raise ValueError("stage must be primary or verify")
    if stage == "primary" and primary_config is None:
        raise ValueError("A primary model configuration is required")
    if stage == "verify" and verifier_config is None:
        raise ValueError("A separate verifier configuration is required")
    if retries < 0:
        raise ValueError("retries must be non-negative")
    tasks = list(tasks)
    if not tasks:
        raise ValueError("A model batch requires at least one candidate-visible task")
    if any(not isinstance(task, dict) or not {"task_id", "task_type", "texts"}.issubset(task) for task in tasks):
        raise ValueError("Each batch task must include task_id, task_type and texts")
    task_ids = [task["task_id"] for task in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("A model batch cannot contain duplicate task IDs")

    config = verifier_config if stage == "verify" else primary_config
    if config is None:
        raise ValueError("The selected batch stage requires a model configuration")
    adapter = LlamaCppAdapter(config)
    schema = json.loads((Path(__file__).resolve().parents[2] / "schemas" / ("verifier_output.schema.json" if stage == "verify" else "prediction.schema.json")).read_text(encoding="utf-8"))

    with AnnotationDatabase(database_path) as db:
        for task in tasks:
            db.add_task(task)
        primary_annotations = {}
        if stage == "verify":
            for task in tasks:
                row = db.connection.execute(
                    "SELECT annotation_id, raw_submission_json, model_id, model_version, run_id FROM annotations "
                    "WHERE task_id=? AND annotator_type='machine' AND annotation_source='llm_primary' "
                    "ORDER BY created_at DESC, annotation_version DESC LIMIT 1",
                    (task["task_id"],),
                ).fetchone()
                if row is not None:
                    primary_annotations[task["task_id"]] = row
            primary_model_record = {
                "selection": "latest_machine_primary_per_task",
                "annotations": {
                    task_id: {
                        "annotation_id": row["annotation_id"],
                        "model_id": row["model_id"],
                        "model_version": row["model_version"],
                        "annotation_run_id": row["run_id"],
                    }
                    for task_id, row in primary_annotations.items()
                },
            }
        else:
            primary_model_record = {
                "provider": primary_config.provider,
                "model_id": primary_config.model_id,
                "model_version": primary_config.model_version,
                "config_hash": primary_config.canonical_config_hash(),
            }
        batch_id = db.create_batch_run(
            f"{stage}-batch",
            primary_model_record,
            f"{stage}-prompt-v1",
            config.canonical_config_hash(),
            {"provider": verifier_config.provider, "model_id": verifier_config.model_id, "model_version": verifier_config.model_version, "config_hash": verifier_config.canonical_config_hash()} if verifier_config else None,
        )
        annotation_run_id = None
        if stage == "primary":
            annotation_run_id = db.create_run(
                "machine-primary",
                {
                    "batch_run_id": batch_id,
                    "provider": primary_config.provider,
                    "endpoint": primary_config.endpoint,
                    "configuration_hash": primary_config.canonical_config_hash(),
                    "retries": retries,
                },
                {"primary": {"model_id": primary_config.model_id, "model_version": primary_config.model_version}},
                {"primary": "primary-prompt-v1"},
            )
        counts = {"passed": 0, "failed": 0, "retry_attempts": 0}
        for task in tasks:
            attempts = 0
            while attempts <= retries:
                attempts += 1
                try:
                    if stage == "verify":
                        existing = primary_annotations.get(task["task_id"])
                        if existing is None:
                            raise ValueError("Verifier requires a persisted machine primary annotation")
                        if existing["model_id"] == config.model_id:
                            raise ValueError("Verifier model_id must differ from the primary model_id")
                        proposed = json.loads(existing["raw_submission_json"])
                        annotation_id = existing["annotation_id"]
                        result = adapter.verify(task, proposed, _task_prompt(stage), schema)
                    else:
                        result = adapter.annotate(task, _task_prompt(stage), schema)
                    output = result["output"]
                    raw_output = result.get("raw_output")
                    if not isinstance(raw_output, str):
                        raw_output = json.dumps(output, ensure_ascii=False)
                    annotation_id = annotation_id if stage == "verify" else None
                    verification_id = None
                    if stage == "primary":
                        annotation_id = db.submit_annotation(
                            task["task_id"], "local-primary", "machine", "llm_primary", "text_grounded", output,
                            run_id=annotation_run_id,
                            confidence=output.get("confidence"),
                            uncertainty={"status": "not_calibrated", "confidence": output.get("confidence"), "calibrated": False},
                            model_id=config.model_id,
                            model_version=config.model_version,
                            prompt_or_rule_hash=hashlib.sha256(_task_prompt(stage).encode("utf-8")).hexdigest(),
                        )
                    else:
                        verification_id = db.add_verification(annotation_id or "", "local-verifier", output)
                    db.record_batch_result(batch_id, task["task_id"], stage, "passed", attempts, raw_output, annotation_id=annotation_id, verification_id=verification_id)
                    counts["passed"] += 1
                    break
                except LocalModelError as exc:
                    if attempts <= retries:
                        counts["retry_attempts"] += 1
                        time.sleep(0.01)
                        continue
                    db.record_batch_result(batch_id, task["task_id"], stage, "failed", attempts, error_type=type(exc).__name__, error_detail=str(exc))
                    counts["failed"] += 1
                except Exception as exc:
                    db.record_batch_result(batch_id, task["task_id"], stage, "failed", attempts, error_type=type(exc).__name__, error_detail=str(exc))
                    counts["failed"] += 1
                    break
        status = "completed_with_errors" if counts["failed"] else "completed"
        db.complete_batch_run(batch_id, status)
        if annotation_run_id is not None:
            db.complete_run(annotation_run_id, status)
        return {"batch_run_id": batch_id, "annotation_run_id": annotation_run_id, **counts, "status": status}
