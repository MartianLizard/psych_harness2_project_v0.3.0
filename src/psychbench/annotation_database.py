"""Persistent SQLite storage for the hybrid annotation workflow.

Candidate-visible and oracle/realization data remain in separate stores.  This
database contains no profile or generator oracle joins.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from jsonschema import Draft202012Validator

SCHEMA_VERSION = 3
allowed_decisions = {"accepted", "corrected", "insufficient_evidence", "no_consensus"}


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


MIGRATIONS = {
    1: """
    CREATE TABLE schema_migrations (
        version INTEGER PRIMARY KEY,
        applied_at TEXT NOT NULL
    );

    CREATE TABLE annotation_runs (
        run_id TEXT PRIMARY KEY,
        run_type TEXT NOT NULL,
        configuration_json TEXT NOT NULL,
        model_version_json TEXT NOT NULL,
        prompt_version_json TEXT NOT NULL,
        schema_version TEXT NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL,
        completed_at TEXT
    );

    CREATE TABLE annotation_tasks (
        task_id TEXT PRIMARY KEY,
        source_text_hash TEXT NOT NULL,
        task_type TEXT NOT NULL,
        dataset_split_reference TEXT,
        annotation_status TEXT NOT NULL,
        visible_task_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(task_id, source_text_hash)
    );

    CREATE TABLE annotations (
        annotation_id TEXT PRIMARY KEY,
        task_id TEXT NOT NULL REFERENCES annotation_tasks(task_id) ON DELETE RESTRICT,
        run_id TEXT REFERENCES annotation_runs(run_id) ON DELETE RESTRICT,
        annotator_id TEXT NOT NULL,
        annotator_type TEXT NOT NULL,
        annotation_source TEXT NOT NULL,
        target TEXT NOT NULL,
        content_json TEXT NOT NULL,
        raw_submission_json TEXT NOT NULL,
        confidence REAL,
        uncertainty_json TEXT NOT NULL,
        annotation_version INTEGER NOT NULL,
        schema_version TEXT NOT NULL,
        input_text_hash TEXT NOT NULL,
        prompt_or_rule_hash TEXT,
        model_id TEXT,
        model_version TEXT,
        validated INTEGER NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(task_id, annotator_id, annotation_source, annotation_version)
    );

    CREATE TABLE evidence_spans (
        span_id TEXT PRIMARY KEY,
        annotation_id TEXT NOT NULL REFERENCES annotations(annotation_id) ON DELETE CASCADE,
        claim_id TEXT,
        text_id TEXT NOT NULL,
        start_offset INTEGER NOT NULL,
        end_offset INTEGER NOT NULL,
        quote TEXT NOT NULL,
        relationship TEXT NOT NULL,
        UNIQUE(annotation_id, claim_id, text_id, start_offset, end_offset)
    );

    CREATE TABLE verification_results (
        verification_id TEXT PRIMARY KEY,
        annotation_id TEXT NOT NULL REFERENCES annotations(annotation_id) ON DELETE CASCADE,
        verifier_id TEXT NOT NULL,
        verifier_model_id TEXT,
        verifier_model_version TEXT,
        prompt_version TEXT,
        status TEXT NOT NULL,
        issues_json TEXT NOT NULL,
        confidence REAL,
        uncertainty_json TEXT NOT NULL,
        verified_at TEXT NOT NULL
    );

    CREATE TABLE human_reviews (
        review_id TEXT PRIMARY KEY,
        original_annotation_id TEXT NOT NULL REFERENCES annotations(annotation_id) ON DELETE RESTRICT,
        reviewer_id TEXT NOT NULL,
        decision TEXT NOT NULL,
        corrected_annotation_id TEXT REFERENCES annotations(annotation_id) ON DELETE RESTRICT,
        adjudication_status TEXT NOT NULL,
        rationale TEXT NOT NULL,
        created_at TEXT NOT NULL
    );

    CREATE TABLE annotation_provenance (
        provenance_id TEXT PRIMARY KEY,
        annotation_id TEXT NOT NULL REFERENCES annotations(annotation_id) ON DELETE CASCADE,
        prompt_version TEXT,
        model_version TEXT,
        rule_version TEXT,
        schema_version TEXT NOT NULL,
        input_content_hash TEXT NOT NULL,
        configuration_hash TEXT NOT NULL,
        created_at TEXT NOT NULL
    );

    CREATE INDEX annotation_tasks_status_idx ON annotation_tasks(annotation_status);
    CREATE INDEX annotations_task_idx ON annotations(task_id, annotation_version);
    CREATE INDEX verification_annotation_idx ON verification_results(annotation_id);
    CREATE INDEX review_original_idx ON human_reviews(original_annotation_id);
    """,
    2: """
    CREATE TABLE annotation_assignments (
        assignment_id TEXT PRIMARY KEY,
        task_id TEXT NOT NULL REFERENCES annotation_tasks(task_id) ON DELETE RESTRICT,
        annotator_id TEXT NOT NULL,
        batch_id TEXT,
        status TEXT NOT NULL,
        randomized_seed TEXT,
        assigned_at TEXT NOT NULL,
        completed_at TEXT,
        UNIQUE(task_id, annotator_id)
    );

    CREATE TABLE adjudication_tasks (
        adjudication_task_id TEXT PRIMARY KEY,
        task_id TEXT NOT NULL REFERENCES annotation_tasks(task_id) ON DELETE RESTRICT,
        source_annotation_ids_json TEXT NOT NULL,
        adjudicator_id TEXT,
        status TEXT NOT NULL,
        disagreement_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        completed_at TEXT
    );

    CREATE TABLE submission_rejections (
        rejection_id TEXT PRIMARY KEY,
        task_id TEXT NOT NULL REFERENCES annotation_tasks(task_id) ON DELETE RESTRICT,
        annotator_id TEXT NOT NULL,
        raw_submission_json TEXT NOT NULL,
        reason TEXT NOT NULL,
        rejected_at TEXT NOT NULL
    );

    CREATE INDEX assignment_task_idx ON annotation_assignments(task_id, status);
    CREATE INDEX adjudication_task_idx ON adjudication_tasks(task_id, status);
    """,
    3: """
    CREATE TABLE model_batch_runs (
        batch_run_id TEXT PRIMARY KEY,
        run_type TEXT NOT NULL,
        primary_model_json TEXT NOT NULL,
        verifier_model_json TEXT,
        prompt_version TEXT NOT NULL,
        configuration_hash TEXT NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL,
        completed_at TEXT
    );

    CREATE TABLE model_batch_results (
        result_id TEXT PRIMARY KEY,
        batch_run_id TEXT NOT NULL REFERENCES model_batch_runs(batch_run_id) ON DELETE RESTRICT,
        task_id TEXT NOT NULL REFERENCES annotation_tasks(task_id) ON DELETE RESTRICT,
        stage TEXT NOT NULL,
        status TEXT NOT NULL,
        attempts INTEGER NOT NULL,
        raw_output TEXT,
        error_type TEXT,
        error_detail TEXT,
        annotation_id TEXT,
        verification_id TEXT,
        recorded_at TEXT NOT NULL
    );

    CREATE INDEX batch_result_idx ON model_batch_results(batch_run_id, task_id, stage);
    """,
}


class AnnotationDatabase:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.execute("PRAGMA journal_mode=WAL")
        self._migrate()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "AnnotationDatabase":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _migrate(self) -> None:
        has_migrations = self.connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
        ).fetchone()
        if not has_migrations:
            current = 0
        else:
            row = self.connection.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
            current = row[0] or 0
        for version in range(current + 1, SCHEMA_VERSION + 1):
            if version not in MIGRATIONS:
                raise RuntimeError(f"Missing migration for annotation database schema version {version}")
            with self.connection:
                self.connection.executescript(MIGRATIONS[version])
                self.connection.execute(
                    "INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                    (version, utc_now()),
                )
        applied = self.connection.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0]
        if applied != SCHEMA_VERSION:
            raise RuntimeError(f"Unsupported annotation database schema version: {applied}")

    def create_run(self, run_type: str, configuration: dict[str, Any], model_versions: dict[str, Any], prompt_versions: dict[str, Any], status: str = "running") -> str:
        run_id = f"run-{uuid.uuid4().hex}"
        with self.connection:
            self.connection.execute(
                "INSERT INTO annotation_runs(run_id, run_type, configuration_json, model_version_json, prompt_version_json, schema_version, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (run_id, run_type, _canonical(configuration), _canonical(model_versions), _canonical(prompt_versions), "1.0", status, utc_now()),
            )
        return run_id

    def add_task(self, task: dict[str, Any], dataset_split_reference: str | None = None) -> None:
        task_id = task["task_id"]
        source_hash = hashlib_sha256(_canonical({"texts": task["texts"], "visible_metadata": task.get("visible_metadata", {})}))
        with self.connection:
            self.connection.execute(
                "INSERT OR IGNORE INTO annotation_tasks(task_id, source_text_hash, task_type, dataset_split_reference, annotation_status, visible_task_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (task_id, source_hash, task["task_type"], dataset_split_reference, "pending", _canonical(task), utc_now()),
            )

    def submit_annotation(self, task_id: str, annotator_id: str, annotator_type: str, source: str, target: str, raw_submission: dict[str, Any], *, run_id: str | None = None, confidence: float | None = None, uncertainty: dict[str, Any] | None = None, model_id: str | None = None, model_version: str | None = None, prompt_or_rule_hash: str | None = None) -> str:
        task = self.connection.execute("SELECT visible_task_json FROM annotation_tasks WHERE task_id=?", (task_id,)).fetchone()
        if task is None:
            raise ValueError(f"Unknown annotation task: {task_id}")
        if confidence is not None and not (0.0 <= confidence <= 1.0):
            raise ValueError("confidence must be in [0,1]")
        next_version = self.connection.execute(
            "SELECT COALESCE(MAX(annotation_version), 0) + 1 FROM annotations WHERE task_id=? AND annotator_id=? AND annotation_source=?",
            (task_id, annotator_id, source),
        ).fetchone()[0]
        annotation_id = f"ann-{uuid.uuid4().hex}"
        raw_hash = hashlib_sha256(_canonical(raw_submission))
        uncertainty = uncertainty or {"status": "insufficient_evidence", "confidence": confidence, "calibrated": False}
        visible = json.loads(task["visible_task_json"])
        known = {item["text_id"]: item["text"] for item in visible["texts"]}
        span_rows: list[tuple[Any, ...]] = []
        for claim_index, claim in enumerate(raw_submission.get("claims", [])):
            for span in claim.get("evidence_spans", []):
                text_id = span["text_id"]
                if text_id not in known:
                    raise ValueError(f"Claim {claim_index} uses text outside the task")
                source_text = known[text_id]
                start, end = span["start"], span["end"]
                if not (0 <= start < end <= len(source_text)):
                    raise ValueError(f"Claim {claim_index} has invalid span offsets")
                if source_text[start:end] != span["quote"]:
                    raise ValueError(f"Claim {claim_index} quote mismatch")
                span_rows.append((f"span-{uuid.uuid4().hex}", annotation_id, claim.get("claim_id"), text_id, start, end, span["quote"], claim.get("claim_type", "explicit")))

        with self.connection:
            self.connection.execute(
                "INSERT INTO annotations(annotation_id, task_id, run_id, annotator_id, annotator_type, annotation_source, target, content_json, raw_submission_json, confidence, uncertainty_json, annotation_version, schema_version, input_text_hash, prompt_or_rule_hash, model_id, model_version, validated, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (annotation_id, task_id, run_id, annotator_id, annotator_type, source, target, _canonical(raw_submission.get("claims", [])), _canonical(raw_submission), confidence, _canonical(uncertainty), next_version, "1.0", raw_hash, prompt_or_rule_hash, model_id, model_version, 1, utc_now()),
            )
            self.connection.execute("UPDATE annotation_tasks SET annotation_status='submitted' WHERE task_id=?", (task_id,))
            self.connection.executemany(
                "INSERT OR IGNORE INTO evidence_spans(span_id, annotation_id, claim_id, text_id, start_offset, end_offset, quote, relationship) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [(span[0], annotation_id, span[2], span[3], span[4], span[5], span[6], span[7]) for span in span_rows],
            )
        return annotation_id

    def create_batch_run(self, run_type: str, primary_model: dict[str, Any], prompt_version: str, configuration_hash: str, verifier_model: dict[str, Any] | None = None) -> str:
        batch_run_id = f"batch-{uuid.uuid4().hex}"
        with self.connection:
            self.connection.execute(
                "INSERT INTO model_batch_runs(batch_run_id, run_type, primary_model_json, verifier_model_json, prompt_version, configuration_hash, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (batch_run_id, run_type, _canonical(primary_model), _canonical(verifier_model) if verifier_model else None, prompt_version, configuration_hash, "running", utc_now()),
            )
        return batch_run_id

    def record_batch_result(self, batch_run_id: str, task_id: str, stage: str, status: str, attempts: int, raw_output: str | None = None, error_type: str | None = None, error_detail: str | None = None, annotation_id: str | None = None, verification_id: str | None = None) -> str:
        if self.connection.execute("SELECT 1 FROM model_batch_runs WHERE batch_run_id=?", (batch_run_id,)).fetchone() is None:
            raise ValueError(f"Unknown batch run: {batch_run_id}")
        if self.connection.execute("SELECT 1 FROM annotation_tasks WHERE task_id=?", (task_id,)).fetchone() is None:
            raise ValueError(f"Unknown annotation task: {task_id}")
        result_id = f"batch-result-{uuid.uuid4().hex}"
        with self.connection:
            self.connection.execute(
                "INSERT INTO model_batch_results(result_id, batch_run_id, task_id, stage, status, attempts, raw_output, error_type, error_detail, annotation_id, verification_id, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (result_id, batch_run_id, task_id, stage, status, attempts, raw_output, error_type, error_detail, annotation_id, verification_id, utc_now()),
            )
        return result_id

    def complete_batch_run(self, batch_run_id: str, status: str = "completed") -> None:
        result = self.connection.execute(
            "UPDATE model_batch_runs SET status=?, completed_at=? WHERE batch_run_id=?",
            (status, utc_now(), batch_run_id),
        )
        if result.rowcount != 1:
            raise ValueError(f"Unknown batch run: {batch_run_id}")
        self.connection.commit()

    def batch_status(self, batch_run_id: str) -> dict[str, Any]:
        run = self.connection.execute("SELECT * FROM model_batch_runs WHERE batch_run_id=?", (batch_run_id,)).fetchone()
        if run is None:
            raise ValueError(f"Unknown batch run: {batch_run_id}")
        results = self.connection.execute("SELECT * FROM model_batch_results WHERE batch_run_id=? ORDER BY recorded_at", (batch_run_id,)).fetchall()
        return {"run": dict(run), "results": [dict(row) for row in results]}

    def create_assignment(self, task_id: str, annotator_id: str, batch_id: str | None = None, randomized_seed: str | None = None) -> str:
        if self.connection.execute("SELECT 1 FROM annotation_tasks WHERE task_id=?", (task_id,)).fetchone() is None:
            raise ValueError(f"Unknown annotation task: {task_id}")
        existing = self.connection.execute(
            "SELECT assignment_id FROM annotation_assignments WHERE task_id=? AND annotator_id=?",
            (task_id, annotator_id),
        ).fetchone()
        if existing:
            return existing["assignment_id"]
        assignment_id = f"assignment-{uuid.uuid4().hex}"
        with self.connection:
            self.connection.execute(
                "INSERT INTO annotation_assignments(assignment_id, task_id, annotator_id, batch_id, status, randomized_seed, assigned_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (assignment_id, task_id, annotator_id, batch_id, "assigned", randomized_seed, utc_now()),
            )
        return assignment_id

    def assignment_status(self, task_id: str | None = None) -> list[dict[str, Any]]:
        if task_id:
            rows = self.connection.execute("SELECT * FROM annotation_assignments WHERE task_id=? ORDER BY assigned_at", (task_id,)).fetchall()
        else:
            rows = self.connection.execute("SELECT * FROM annotation_assignments ORDER BY assigned_at").fetchall()
        return [dict(row) for row in rows]

    def complete_assignment(self, assignment_id: str) -> None:
        result = self.connection.execute("UPDATE annotation_assignments SET status='completed', completed_at=? WHERE assignment_id=?", (utc_now(), assignment_id))
        if result.rowcount != 1:
            raise ValueError(f"Unknown assignment: {assignment_id}")
        self.connection.commit()

    def reject_submission(self, task_id: str, annotator_id: str, raw_submission: dict[str, Any], reason: str) -> str:
        if self.connection.execute("SELECT 1 FROM annotation_tasks WHERE task_id=?", (task_id,)).fetchone() is None:
            raise ValueError(f"Unknown annotation task: {task_id}")
        rejection_id = f"rejection-{uuid.uuid4().hex}"
        with self.connection:
            self.connection.execute(
                "INSERT INTO submission_rejections(rejection_id, task_id, annotator_id, raw_submission_json, reason, rejected_at) VALUES (?, ?, ?, ?, ?, ?)",
                (rejection_id, task_id, annotator_id, _canonical(raw_submission), reason, utc_now()),
            )
        return rejection_id

    def add_verification(self, annotation_id: str, verifier_id: str, output: dict[str, Any]) -> str:
        if self.connection.execute("SELECT 1 FROM annotations WHERE annotation_id=?", (annotation_id,)).fetchone() is None:
            raise ValueError(f"Unknown annotation: {annotation_id}")
        required = {"verification_status", "claim_result", "issues", "explanation", "relevant_evidence", "confidence", "verifier_model", "prompt_version", "abstained"}
        if not required.issubset(output):
            raise ValueError("Verifier output is missing required fields")
        confidence = output["confidence"]
        if confidence is not None and not (0.0 <= confidence <= 1.0):
            raise ValueError("Verifier confidence must be in [0,1]")
        verification_id = f"verification-{uuid.uuid4().hex}"
        model = output["verifier_model"]
        uncertainty = {"status": "insufficient_evidence" if output["abstained"] else "explicit", "confidence": confidence, "calibrated": False}
        with self.connection:
            self.connection.execute(
                "INSERT INTO verification_results(verification_id, annotation_id, verifier_id, verifier_model_id, verifier_model_version, prompt_version, status, issues_json, confidence, uncertainty_json, verified_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (verification_id, annotation_id, verifier_id, model["model_id"], model["model_version"], output["prompt_version"], output["verification_status"], _canonical(output["issues"]), confidence, _canonical(uncertainty), utc_now()),
            )
        return verification_id

    def create_adjudication_task(self, task_id: str, source_annotation_ids: Iterable[str], disagreement: dict[str, Any], adjudicator_id: str | None = None) -> str:
        source_ids = list(source_annotation_ids)
        if not source_ids:
            raise ValueError("Adjudication task requires source annotations")
        adjudication_task_id = f"adjudication-task-{uuid.uuid4().hex}"
        with self.connection:
            self.connection.execute(
                "INSERT INTO adjudication_tasks(adjudication_task_id, task_id, source_annotation_ids_json, adjudicator_id, status, disagreement_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (adjudication_task_id, task_id, _canonical(source_ids), adjudicator_id, "pending", _canonical(disagreement), utc_now()),
            )
        return adjudication_task_id

    def adjudication_status(self, task_id: str | None = None) -> list[dict[str, Any]]:
        if task_id:
            rows = self.connection.execute("SELECT * FROM adjudication_tasks WHERE task_id=? ORDER BY created_at", (task_id,)).fetchall()
        else:
            rows = self.connection.execute("SELECT * FROM adjudication_tasks ORDER BY created_at").fetchall()
        return [dict(row) for row in rows]

    def complete_adjudication_task(self, adjudication_task_id: str, adjudicator_id: str) -> None:
        result = self.connection.execute(
            "UPDATE adjudication_tasks SET status='completed', adjudicator_id=?, completed_at=? WHERE adjudication_task_id=?",
            (adjudicator_id, utc_now(), adjudication_task_id),
        )
        if result.rowcount != 1:
            raise ValueError(f"Unknown adjudication task: {adjudication_task_id}")
        self.connection.commit()

    def add_adjudication(self, task_id: str, source_annotation_ids: Iterable[str], adjudicator_id: str, decision: str, adjudicated_annotation: dict[str, Any] | None, rationale: str, consensus: bool) -> str:
        source_ids = list(source_annotation_ids)
        if not source_ids:
            raise ValueError("Adjudication requires at least one source annotation")
        for source_id in source_ids:
            row = self.connection.execute("SELECT task_id FROM annotations WHERE annotation_id=?", (source_id,)).fetchone()
            if row is None:
                raise ValueError(f"Unknown source annotation: {source_id}")
            if row["task_id"] != task_id:
                raise ValueError("Source annotation belongs to another task")
        if decision not in allowed_decisions:
            raise ValueError("Invalid adjudication decision")
        review_id = f"review-{uuid.uuid4().hex}"
        corrected_id = None
        with self.connection:
            if adjudicated_annotation is not None:
                corrected_id = self.submit_annotation(
                    task_id,
                    adjudicator_id,
                    "human_adjudicator",
                    "adjudication",
                    "text_grounded",
                    adjudicated_annotation,
                )
            self.connection.execute(
                "INSERT INTO human_reviews(review_id, original_annotation_id, reviewer_id, decision, corrected_annotation_id, adjudication_status, rationale, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (review_id, source_ids[0], adjudicator_id, decision, corrected_id, "consensus" if consensus else "adjudicated", rationale, utc_now()),
            )
        return review_id

    def status(self, task_id: str) -> dict[str, Any]:
        task = self.connection.execute("SELECT * FROM annotation_tasks WHERE task_id=?", (task_id,)).fetchone()
        if task is None:
            raise ValueError(f"Unknown annotation task: {task_id}")
        annotations = self.connection.execute(
            "SELECT annotation_id, annotator_id, annotator_type, annotation_source, annotation_version, created_at FROM annotations WHERE task_id=? ORDER BY created_at, annotation_id",
            (task_id,),
        ).fetchall()
        return {"task": dict(task), "annotations": [dict(row) for row in annotations]}

    def export_annotations(self, task_id: str | None = None) -> list[dict[str, Any]]:
        clause = "WHERE task_id=?" if task_id else ""
        params = (task_id,) if task_id else ()
        rows = self.connection.execute(f"SELECT * FROM annotations {clause} ORDER BY task_id, created_at, annotation_id", params).fetchall()
        return [dict(row) for row in rows]

    def backup(self, destination: str | Path) -> None:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        target = sqlite3.connect(destination)
        try:
            with target:
                self.connection.backup(target)
        finally:
            target.close()


def hashlib_sha256(value: str) -> str:
    import hashlib
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
