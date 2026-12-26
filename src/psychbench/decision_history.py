"""Append-only decision history and human review of open decisions."""
from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any, Mapping

from .annotation_database import AnnotationDatabase, _canonical, utc_now
from .decision_pipeline import QuestionSet

HUMAN_DECISIONS = ("accept", "reject", "replace", "insufficient_evidence")


def _claim_id(task_id: str, label_id: str) -> str:
    return "claim_" + hashlib.sha256(f"{task_id}:{label_id}".encode("utf-8")).hexdigest()[:32]


def _append(db: AnnotationDatabase, base: Mapping[str, Any], event_type: str, stage: str, payload: Any, **values: Any) -> str:
    event_id = f"decision-{uuid.uuid4().hex}"
    label_id = values.get("label_id")
    row = {
        **base, "event_id": event_id, "event_type": event_type, "stage": stage, "payload_json": _canonical(payload),
        "claim_id": _claim_id(base["task_id"], label_id) if label_id else None, "created_at": utc_now(), **values,
    }
    db.connection.execute(
        f"INSERT INTO decision_events({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})", tuple(row.values()),
    )
    return event_id


def record_cascade(db: AnnotationDatabase, batch_run_id: str, task: Mapping[str, Any], result: Mapping[str, Any]) -> None:
    """Write every step of one task; the caller owns the transaction."""
    versions = result["versions"]
    base = {"batch_run_id": batch_run_id, "task_id": task["task_id"], "ontology_version": versions["ontology"], "question_version": versions["questions"]}
    retrieval = result["retrieval"]
    root = _append(db, base, "retrieval", "retrieval", retrieval, model_json=_canonical(retrieval["model"]) if retrieval["model"] else None,
                   status=retrieval["fallback"] or "used")

    def calls(stage: str, model: Any, rounds: Any, parent: str) -> str:
        for number, item in enumerate(rounds, 1):
            for request in item["requests"]:
                parent = _append(db, base, "model_call", f"{stage}:{number}", request, parent_event_id=parent, model_json=_canonical(model),
                                 input_sha256=request["request_sha256"], output_sha256=request["response_sha256"])
        return parent

    predictions: dict[tuple[str, str], str] = {}
    for stage in result["stages"]:
        last = calls(stage["stage"], stage["model"], stage["rounds"], root)
        for row in stage["labels"]:
            predictions[(stage["stage"], row["label_id"])] = _append(
                db, base, "label_prediction", stage["stage"], {**row, "thresholds": stage["thresholds"]}, parent_event_id=last,
                label_id=row["label_id"], model_json=_canonical(stage["model"]), raw_score=row["screen_score"],
                calibrated_score=row["calibrated_score"], status=row["outcome"], reason=row["reason"],
            )
    checks: dict[str, str] = {}
    for check in result["verifications"]:
        label_id = check["label_id"]
        last = calls("verification", check["model"], [check["result"]], predictions[(check["source_role"], label_id)])
        checks[label_id] = _append(
            db, base, "verification", "verification", {"checks": check["checks"], "disposition": check["disposition"]}, parent_event_id=last,
            label_id=label_id, model_json=_canonical(check["model"]), raw_score=check["checks"]["supported"], status=check["outcome"], reason=check["reason"],
        )
    for row in result["labels"]:
        label_id = row["label_id"]
        parent = checks.get(label_id) or next(
            (predictions[(stage, label_id)] for stage in ("secondary", "correction_secondary", "primary", "correction_primary") if (stage, label_id) in predictions), root)
        _append(db, base, "arbitration", "arbitration", {**row, "models_independent": result["models_independent"]}, parent_event_id=parent,
                label_id=label_id, raw_score=row["screen_score"], calibrated_score=row["calibrated_score"], status=row["outcome"], reason=row["reason"])


def _event(row: Any) -> dict[str, Any]:
    event = dict(row)
    event["payload"] = json.loads(event.pop("payload_json"))
    event["model"] = json.loads(event.pop("model_json") or "null")
    return event


def disagreements(db: AnnotationDatabase) -> list[dict[str, Any]]:
    rows = db.connection.execute("SELECT * FROM decision_events WHERE event_type='arbitration' ORDER BY rowid").fetchall()
    return [event for event in map(_event, rows) if event["payload"]["agreement"] == "disagree"]


def pending_reviews(db: AnnotationDatabase) -> list[dict[str, Any]]:
    """Open decisions with the visible text; model scores are left out so they do not steer the reviewer."""
    rows = db.connection.execute(
        "SELECT e.*, t.visible_task_json FROM decision_events e JOIN annotation_tasks t ON t.task_id=e.task_id "
        "WHERE e.event_type='arbitration' AND e.status='review' AND NOT EXISTS "
        "(SELECT 1 FROM decision_events h WHERE h.parent_event_id=e.event_id AND h.event_type='human_adjudication') ORDER BY e.rowid"
    ).fetchall()
    items = []
    for row in rows:
        task = json.loads(row["visible_task_json"])
        evidence = json.loads(row["payload_json"])["evidence"]
        text = task["texts"][0]["text"]
        items.append({
            "event_id": row["event_id"], "task_id": row["task_id"], "label_id": row["label_id"], "reason": row["reason"], "text": text,
            "quote": text[evidence["start"]:evidence["end"]] if evidence else None,
        })
    return items


def adjudicate(
    db: AnnotationDatabase,
    event_id: str,
    questions: QuestionSet,
    *,
    adjudicator: str,
    decision: str,
    rationale: str,
    replacement: str | None = None,
    supersede: bool = False,
) -> str:
    """Add a human decision linked to the machine decision, which stays unchanged."""
    if decision not in HUMAN_DECISIONS:
        raise ValueError(f"decision must be one of {HUMAN_DECISIONS}")
    if not adjudicator.strip() or not rationale.strip():
        raise ValueError("An adjudicator ID and a rationale are required")
    row = db.connection.execute("SELECT * FROM decision_events WHERE event_id=? AND event_type='arbitration'", (event_id,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown decision: {event_id}")
    if (decision == "replace") != (replacement is not None):
        raise ValueError("A replacement label is required for, and only for, replace")
    if replacement is not None and (replacement == row["label_id"] or not questions.select({replacement})):
        raise ValueError("The replacement must be another label of the ontology")
    previous = db.connection.execute(
        "SELECT event_id FROM decision_events WHERE parent_event_id=? AND event_type='human_adjudication' ORDER BY rowid DESC LIMIT 1", (event_id,),
    ).fetchone()
    if previous is not None and not supersede:
        raise ValueError("This decision was already reviewed; use supersede to add a newer decision")
    base = {key: row[key] for key in ("batch_run_id", "task_id", "ontology_version", "question_version")}
    with db.connection:
        return _append(
            db, base, "human_adjudication", "human", {
                "adjudicator": adjudicator, "rationale": rationale, "replacement": replacement,
                "supersedes": previous["event_id"] if previous else None,
            }, parent_event_id=event_id, label_id=row["label_id"], status=decision, reason="human_decision",
        )


def current_decisions(db: AnnotationDatabase, task_id: str) -> dict[str, dict[str, Any]]:
    """Latest status per label: the newest human decision, otherwise the newest machine decision."""
    rows = db.connection.execute(
        "SELECT * FROM decision_events WHERE task_id=? AND event_type IN ('arbitration', 'human_adjudication') ORDER BY rowid", (task_id,),
    ).fetchall()
    latest: dict[str, dict[str, Any]] = {}
    for event in map(_event, rows):
        known = latest.get(event["label_id"])
        if known is None or event["event_type"] == "human_adjudication" or known["event_type"] == "arbitration":
            latest[event["label_id"]] = event
    return latest
