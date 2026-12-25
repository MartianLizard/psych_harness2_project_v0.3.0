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
    primary_config: LocalModelConfig,
    verifier_config: LocalModelConfig | None = None,
    retries: int = 1,
) -> dict[str, Any]:
    if stage not in {"primary", "verify"}:
        raise ValueError("stage must be primary or verify")
    if stage == "verify" and verifier_config is None:
        raise ValueError("A separate verifier configuration is required")
    if retries < 0:
        raise ValueError("retries must be non-negative")

    config = verifier_config if stage == "verify" else primary_config
    adapter = LlamaCppAdapter(config)
    schema = json.loads((Path(__file__).resolve().parents[2] / "schemas" / ("verifier_output.schema.json" if stage == "verify" else "prediction.schema.json")).read_text(encoding="utf-8"))

    with AnnotationDatabase(database_path) as db:
        batch_id = db.create_batch_run(
            f"{stage}-batch",
            {"provider": primary_config.provider, "model_id": primary_config.model_id, "model_version": primary_config.model_version, "config_hash": primary_config.canonical_config_hash()},
            f"{stage}-prompt-v1",
            config.canonical_config_hash(),
            {"provider": verifier_config.provider, "model_id": verifier_config.model_id, "model_version": verifier_config.model_version, "config_hash": verifier_config.canonical_config_hash()} if verifier_config else None,
        )
        counts = {"passed": 0, "failed": 0, "retry_attempts": 0}
        for task in tasks:
            db.add_task(task)
            attempts = 0
            while attempts <= retries:
                attempts += 1
                counts["retry_attempts"] += attempts - 1
                try:
                    if stage == "verify":
                        existing = db.connection.execute(
                            "SELECT annotation_id, raw_submission_json FROM annotations WHERE task_id=? ORDER BY created_at DESC LIMIT 1",
                            (task["task_id"],),
                        ).fetchone()
                        if existing is None:
                            raise ValueError("Verifier requires a persisted primary annotation")
                        proposed = json.loads(existing["raw_submission_json"])
                        annotation_id = existing["annotation_id"]
                        result = adapter.verify(task, proposed, _task_prompt(stage), schema)
                    else:
                        result = adapter.annotate(task, _task_prompt(stage), schema)
                    output = result["output"]
                    annotation_id = annotation_id if stage == "verify" else None
                    verification_id = None
                    if stage == "primary":
                        annotation_id = db.submit_annotation(
                            task["task_id"], "local-primary", "machine", "llm_primary", "text_grounded", output,
                            run_id=None,
                            confidence=output.get("confidence"),
                            uncertainty={"status": "not_calibrated", "confidence": output.get("confidence"), "calibrated": False},
                            model_id=config.model_id,
                            model_version=config.model_version,
                            prompt_or_rule_hash=hashlib.sha256(_task_prompt(stage).encode("utf-8")).hexdigest(),
                        )
                    else:
                        verification_id = db.add_verification(annotation_id or "", "local-verifier", output)
                    db.record_batch_result(batch_id, task["task_id"], stage, "passed", attempts, json.dumps(output, ensure_ascii=False), annotation_id=annotation_id, verification_id=verification_id)
                    counts["passed"] += 1
                    break
                except LocalModelError as exc:
                    if attempts <= retries:
                        time.sleep(0.01)
                        continue
                    db.record_batch_result(batch_id, task["task_id"], stage, "failed", attempts, error_type=type(exc).__name__, error_detail=str(exc))
                    counts["failed"] += 1
                except Exception as exc:
                    if attempts <= retries:
                        time.sleep(0.01)
                        continue
                    db.record_batch_result(batch_id, task["task_id"], stage, "failed", attempts, error_type=type(exc).__name__, error_detail=str(exc))
                    counts["failed"] += 1
        db.complete_batch_run(batch_id, "completed" if counts["failed"] == 0 else "completed_with_errors")
        return {"batch_run_id": batch_id, **counts, "status": "completed_with_errors" if counts["failed"] else "completed"}
