"""Run the decision pipeline over candidate tasks and persist every outcome."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .annotation_database import AnnotationDatabase
from .decision_models import TypedDecisionAdapter
from .decision_pipeline import RULES_VERSION, QuestionSet, UnsupportedTaskError, run_decision_pipeline

SOURCE = "decision_model"


def load_candidate_tasks(run_path: str | Path) -> list[dict[str, Any]]:
    tasks_dir = Path(run_path) / "candidate" / "tasks"
    if not tasks_dir.is_dir():
        raise ValueError("Decision runs require candidate/tasks")
    tasks = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(tasks_dir.glob("*.json"))]
    if not tasks:
        raise ValueError("No candidate-visible tasks found")
    return tasks


def run_decision_batch(
    database_path: str | Path,
    tasks: Iterable[dict[str, Any]],
    adapter: TypedDecisionAdapter,
    questions: QuestionSet,
) -> dict[str, Any]:
    """Persist proposals, review items, skips and failures; a failure is never a 'no'."""
    tasks = list(tasks)
    if not tasks or len({task["task_id"] for task in tasks}) != len(tasks):
        raise ValueError("A decision batch needs at least one task and unique task IDs")
    model = adapter.identify_model()  # Fail before anything is written or sent.
    version = model.get("digest") or "unversioned"
    rule_hash = hashlib.sha256(f"{RULES_VERSION}:{questions.content_sha256}".encode("utf-8")).hexdigest()
    low, high = questions.thresholds_for(model)
    configuration = {
        "model": model,
        "rules": RULES_VERSION,
        "questions": questions.version,
        "questions_sha256": questions.content_sha256,
        "thresholds": {"low": low, "high": high},
    }
    counts = {"passed": 0, "skipped": 0, "failed": 0}
    outcomes: Counter[str] = Counter()
    proposals: list[dict[str, Any]] = []
    reviews: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    input_tokens = 0
    with AnnotationDatabase(database_path) as db:
        for task in tasks:
            db.add_task(task)
        batch_id = db.create_batch_run(
            "decision-batch", model, f"decision-questions-{questions.version}",
            hashlib.sha256(json.dumps(configuration, sort_keys=True).encode("utf-8")).hexdigest(),
        )
        run_id = db.create_run(
            "decision-model", {"batch_run_id": batch_id, **configuration}, {"decision": model},
            {"decision": f"decision-questions-{questions.version}"},
        )
        for task in tasks:
            task_id = task["task_id"]
            try:
                result = run_decision_pipeline(task, adapter, questions)
                annotation_id = db.submit_annotation(
                    task_id, "decision-pipeline", "machine", SOURCE, "text_grounded", result["prediction"],
                    run_id=run_id,
                    uncertainty={"status": "not_calibrated", "confidence": None, "calibrated": False},
                    model_id=model["model"], model_version=version, prompt_or_rule_hash=rule_hash,
                )
                db.record_batch_result(batch_id, task_id, "decision", "passed", 1, json.dumps(result, ensure_ascii=False), annotation_id=annotation_id)
            except UnsupportedTaskError as exc:
                db.record_batch_result(batch_id, task_id, "decision", "skipped", 0, error_type=type(exc).__name__, error_detail=str(exc))
                counts["skipped"] += 1
                continue
            except Exception as exc:
                db.record_batch_result(batch_id, task_id, "decision", "failed", 1, error_type=type(exc).__name__, error_detail=str(exc))
                counts["failed"] += 1
                failures.append({"task_id": task_id, "error_type": type(exc).__name__, "detail": str(exc)})
                continue
            counts["passed"] += 1
            for round_result in result["rounds"]:
                for request in round_result["requests"]:
                    usage = request["usage"] if isinstance(request["usage"], dict) else {}
                    tokens = usage.get("input_tokens", usage.get("total_input_tokens"))
                    input_tokens += tokens if isinstance(tokens, int) else 0
            for row in result["labels"]:
                outcomes[row["outcome"]] += 1
                item = {"task_id": task_id, "label_id": row["label_id"], "screen_score": row["screen_score"]}
                if row["outcome"] == "proposed":
                    proposals.append(item)
                elif row["outcome"] == "review":
                    reviews.append({**item, "reason": row["reason"]})
        status = "completed_with_errors" if counts["failed"] else "completed"
        db.complete_batch_run(batch_id, status)
        db.complete_run(run_id, status)
    return {
        "batch_run_id": batch_id,
        "annotation_run_id": run_id,
        "status": status,
        "configuration": configuration,
        "calibrated": False,
        **counts,
        "label_outcomes": dict(sorted(outcomes.items())),
        "input_tokens": input_tokens,
        "proposals": proposals,
        "review_items": reviews,
        "failures": failures,
    }
