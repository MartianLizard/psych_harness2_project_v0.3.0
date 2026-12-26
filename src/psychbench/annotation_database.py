"""Persistent SQLite storage for the hybrid annotation workflow.

Candidate-visible and oracle/realization data remain in separate stores.  This
database contains no profile or generator oracle joins.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
from contextlib import nullcontext
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from jsonschema import Draft202012Validator

SCHEMA_VERSION = 6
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
    4: """
    CREATE TABLE calibration_datasets (
        dataset_id TEXT PRIMARY KEY,
        model_id TEXT NOT NULL,
        model_version TEXT NOT NULL,
        split_id TEXT NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('calibration', 'evaluation')),
        content_sha256 TEXT NOT NULL,
        sample_count INTEGER NOT NULL CHECK (sample_count > 0),
        created_at TEXT NOT NULL
    );

    CREATE TABLE calibration_samples (
        dataset_id TEXT NOT NULL REFERENCES calibration_datasets(dataset_id) ON DELETE RESTRICT,
        sample_id_sha256 TEXT NOT NULL,
        confidence REAL CHECK (confidence IS NULL OR confidence BETWEEN 0.0 AND 1.0),
        correct INTEGER NOT NULL CHECK (correct IN (0, 1)),
        abstained INTEGER NOT NULL CHECK (abstained IN (0, 1)),
        PRIMARY KEY(dataset_id, sample_id_sha256)
    );

    CREATE TABLE calibration_runs (
        calibration_run_id TEXT PRIMARY KEY,
        model_id TEXT NOT NULL,
        model_version TEXT NOT NULL,
        method TEXT NOT NULL CHECK (method IN ('temperature_scaling', 'isotonic_regression')),
        calibration_dataset_id TEXT NOT NULL REFERENCES calibration_datasets(dataset_id) ON DELETE RESTRICT,
        evaluation_dataset_id TEXT NOT NULL REFERENCES calibration_datasets(dataset_id) ON DELETE RESTRICT,
        fitted_parameters_json TEXT NOT NULL,
        calibration_metrics_json TEXT NOT NULL,
        evaluation_metrics_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    );

    CREATE INDEX calibration_samples_dataset_idx ON calibration_samples(dataset_id);
    CREATE INDEX calibration_runs_model_idx ON calibration_runs(model_id, model_version, created_at);
    """,
    5: """
    CREATE TABLE people (
        person_id TEXT PRIMARY KEY,
        link_scope_id TEXT NOT NULL,
        pseudonym_method TEXT NOT NULL,
        pseudonym_version TEXT NOT NULL,
        created_at TEXT NOT NULL
    );

    CREATE TABLE provenance_records (
        provenance_id TEXT PRIMARY KEY,
        source_type TEXT NOT NULL,
        source_namespace TEXT,
        source_record_sha256 TEXT,
        observation_type TEXT NOT NULL,
        reporter_person_id TEXT REFERENCES people(person_id) ON DELETE RESTRICT,
        observer_person_id TEXT REFERENCES people(person_id) ON DELETE RESTRICT,
        confidence REAL CHECK (confidence IS NULL OR confidence BETWEEN 0.0 AND 1.0),
        uncertainty_json TEXT NOT NULL,
        recorded_at TEXT,
        created_at TEXT NOT NULL,
        details_json TEXT NOT NULL
    );

    CREATE TABLE cases (
        case_id TEXT PRIMARY KEY,
        case_type TEXT NOT NULL,
        source_namespace TEXT,
        source_record_sha256 TEXT,
        occurred_at TEXT,
        time_status TEXT NOT NULL,
        provenance_id TEXT NOT NULL REFERENCES provenance_records(provenance_id) ON DELETE RESTRICT,
        created_at TEXT NOT NULL
    );

    CREATE TABLE case_task_links (
        case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE RESTRICT,
        task_id TEXT NOT NULL REFERENCES annotation_tasks(task_id) ON DELETE RESTRICT,
        link_type TEXT NOT NULL,
        provenance_id TEXT REFERENCES provenance_records(provenance_id) ON DELETE RESTRICT,
        created_at TEXT NOT NULL,
        PRIMARY KEY(case_id, task_id)
    );

    CREATE TABLE interactions (
        interaction_id TEXT PRIMARY KEY,
        case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE RESTRICT,
        source_namespace TEXT,
        source_interaction_sha256 TEXT,
        occurred_at TEXT,
        time_status TEXT NOT NULL,
        provenance_id TEXT NOT NULL REFERENCES provenance_records(provenance_id) ON DELETE RESTRICT,
        created_at TEXT NOT NULL,
        UNIQUE(source_namespace, source_interaction_sha256)
    );

    CREATE TABLE interaction_participants (
        participant_id TEXT PRIMARY KEY,
        interaction_id TEXT NOT NULL REFERENCES interactions(interaction_id) ON DELETE RESTRICT,
        person_id TEXT REFERENCES people(person_id) ON DELETE RESTRICT,
        entity_kind TEXT NOT NULL,
        provenance_id TEXT NOT NULL REFERENCES provenance_records(provenance_id) ON DELETE RESTRICT,
        created_at TEXT NOT NULL,
        CHECK ((entity_kind='person' AND person_id IS NOT NULL) OR (entity_kind<>'person' AND person_id IS NULL))
    );

    CREATE TABLE participant_roles (
        role_assertion_id TEXT PRIMARY KEY,
        participant_id TEXT NOT NULL REFERENCES interaction_participants(participant_id) ON DELETE RESTRICT,
        role_code TEXT NOT NULL,
        information_status TEXT NOT NULL,
        confidence REAL CHECK (confidence IS NULL OR confidence BETWEEN 0.0 AND 1.0),
        provenance_id TEXT NOT NULL REFERENCES provenance_records(provenance_id) ON DELETE RESTRICT,
        created_at TEXT NOT NULL
    );

    CREATE TABLE interaction_context (
        context_id TEXT PRIMARY KEY,
        interaction_id TEXT NOT NULL REFERENCES interactions(interaction_id) ON DELETE RESTRICT,
        dimension TEXT NOT NULL,
        value_json TEXT,
        information_status TEXT NOT NULL,
        confidence REAL CHECK (confidence IS NULL OR confidence BETWEEN 0.0 AND 1.0),
        provenance_id TEXT NOT NULL REFERENCES provenance_records(provenance_id) ON DELETE RESTRICT,
        created_at TEXT NOT NULL
    );

    CREATE TABLE interaction_reports (
        report_id TEXT PRIMARY KEY,
        interaction_id TEXT NOT NULL REFERENCES interactions(interaction_id) ON DELETE RESTRICT,
        reporter_person_id TEXT REFERENCES people(person_id) ON DELETE RESTRICT,
        reporter_entity_kind TEXT NOT NULL,
        observer_person_id TEXT REFERENCES people(person_id) ON DELETE RESTRICT,
        observer_entity_kind TEXT NOT NULL,
        observation_type TEXT NOT NULL,
        source_record_sha256 TEXT,
        provenance_id TEXT NOT NULL REFERENCES provenance_records(provenance_id) ON DELETE RESTRICT,
        created_at TEXT NOT NULL,
        CHECK ((reporter_entity_kind='person' AND reporter_person_id IS NOT NULL) OR (reporter_entity_kind<>'person' AND reporter_person_id IS NULL)),
        CHECK ((observer_entity_kind='person' AND observer_person_id IS NOT NULL) OR (observer_entity_kind<>'person' AND observer_person_id IS NULL))
    );

    CREATE TABLE relationship_assertions (
        relationship_assertion_id TEXT PRIMARY KEY,
        case_id TEXT REFERENCES cases(case_id) ON DELETE RESTRICT,
        person_a_id TEXT NOT NULL REFERENCES people(person_id) ON DELETE RESTRICT,
        person_b_id TEXT NOT NULL REFERENCES people(person_id) ON DELETE RESTRICT,
        relationship_type TEXT NOT NULL,
        status TEXT NOT NULL,
        confidence REAL CHECK (confidence IS NULL OR confidence BETWEEN 0.0 AND 1.0),
        valid_from TEXT,
        valid_to TEXT,
        provenance_id TEXT NOT NULL REFERENCES provenance_records(provenance_id) ON DELETE RESTRICT,
        created_at TEXT NOT NULL,
        CHECK (person_a_id <> person_b_id)
    );

    CREATE INDEX interactions_case_idx ON interactions(case_id, occurred_at);
    CREATE INDEX participants_person_idx ON interaction_participants(person_id, interaction_id);
    CREATE INDEX participant_roles_code_idx ON participant_roles(role_code, participant_id);
    CREATE INDEX interaction_context_dimension_idx ON interaction_context(dimension, interaction_id);
    CREATE INDEX interaction_reports_reporter_idx ON interaction_reports(reporter_person_id, created_at);
    CREATE INDEX case_task_links_task_idx ON case_task_links(task_id);
    CREATE INDEX relationship_assertions_people_idx ON relationship_assertions(person_a_id, person_b_id, valid_from);

    CREATE VIEW person_interaction_roles AS
        SELECT ip.person_id, ip.interaction_id, i.case_id, pr.role_code, pr.information_status, pr.provenance_id
        FROM interaction_participants ip
        JOIN interactions i ON i.interaction_id=ip.interaction_id
        JOIN participant_roles pr ON pr.participant_id=ip.participant_id
        WHERE ip.person_id IS NOT NULL;
    """,
    6: """
    CREATE TABLE decision_events (
        event_id TEXT PRIMARY KEY,
        batch_run_id TEXT NOT NULL REFERENCES model_batch_runs(batch_run_id) ON DELETE RESTRICT,
        task_id TEXT NOT NULL REFERENCES annotation_tasks(task_id) ON DELETE RESTRICT,
        claim_id TEXT,
        label_id TEXT,
        ontology_version TEXT NOT NULL,
        question_version TEXT NOT NULL,
        event_type TEXT NOT NULL CHECK (event_type IN
            ('retrieval', 'model_call', 'label_prediction', 'verification', 'arbitration', 'human_adjudication')),
        stage TEXT NOT NULL,
        parent_event_id TEXT REFERENCES decision_events(event_id) ON DELETE RESTRICT,
        model_json TEXT,
        raw_score REAL CHECK (raw_score IS NULL OR raw_score BETWEEN 0.0 AND 1.0),
        calibrated_score REAL CHECK (calibrated_score IS NULL OR calibrated_score BETWEEN 0.0 AND 1.0),
        status TEXT,
        reason TEXT,
        input_sha256 TEXT,
        output_sha256 TEXT,
        payload_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    );

    CREATE INDEX decision_events_task_idx ON decision_events(task_id, label_id, event_type);
    CREATE INDEX decision_events_parent_idx ON decision_events(parent_event_id);
    CREATE TRIGGER decision_events_no_update BEFORE UPDATE ON decision_events
        BEGIN SELECT RAISE(ABORT, 'decision_events is append-only'); END;
    CREATE TRIGGER decision_events_no_delete BEFORE DELETE ON decision_events
        BEGIN SELECT RAISE(ABORT, 'decision_events is append-only'); END;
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

    def complete_run(self, run_id: str, status: str = "completed") -> None:
        if status not in {"completed", "completed_with_errors", "failed"}:
            raise ValueError("Invalid annotation run status")
        result = self.connection.execute(
            "UPDATE annotation_runs SET status=?, completed_at=? WHERE run_id=?",
            (status, utc_now(), run_id),
        )
        if result.rowcount != 1:
            raise ValueError(f"Unknown annotation run: {run_id}")
        self.connection.commit()

    def persist_calibration_run(
        self,
        *,
        model_id: str,
        model_version: str,
        method: str,
        calibration_split_id: str,
        evaluation_split_id: str,
        calibration_records: list[dict[str, Any]],
        evaluation_records: list[dict[str, Any]],
        fitted_parameters: dict[str, Any],
        calibration_metrics: dict[str, Any],
        evaluation_metrics: dict[str, Any],
    ) -> str:
        if not model_id or not model_version:
            raise ValueError("model_id and model_version are required")
        if method not in {"temperature_scaling", "isotonic_regression"}:
            raise ValueError("Unsupported calibration method")
        if not calibration_split_id or not evaluation_split_id or calibration_split_id == evaluation_split_id:
            raise ValueError("Calibration and evaluation split IDs must be non-empty and distinct")

        def validate_dataset(records: list[dict[str, Any]]) -> tuple[set[str], str]:
            if not isinstance(records, list) or not records:
                raise ValueError("Calibration datasets must be non-empty lists")
            sample_ids: set[str] = set()
            canonical_records = []
            for row in records:
                if not isinstance(row, dict):
                    raise ValueError("Each calibration sample must be a JSON object")
                sample_id = row.get("sample_id")
                confidence = row.get("confidence")
                correct = row.get("correct")
                abstained = row.get("abstained")
                if not isinstance(sample_id, str) or not sample_id:
                    raise ValueError("Each calibration sample requires a non-empty sample_id")
                if sample_id in sample_ids:
                    raise ValueError(f"Duplicate sample_id in calibration dataset: {sample_id}")
                sample_ids.add(sample_id)
                if not isinstance(correct, bool) or not isinstance(abstained, bool):
                    raise ValueError("correct and abstained must be booleans")
                if confidence is None:
                    if not abstained:
                        raise ValueError("Non-abstained samples require a confidence value")
                elif isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                    raise ValueError("confidence must be null or a finite number in [0,1]")
                canonical_records.append({"sample_id": sample_id, "confidence": confidence, "correct": correct, "abstained": abstained})
            canonical_records.sort(key=lambda row: row["sample_id"])
            digest = hashlib_sha256(_canonical(canonical_records))
            return sample_ids, digest

        calibration_ids, calibration_hash = validate_dataset(calibration_records)
        evaluation_ids, evaluation_hash = validate_dataset(evaluation_records)
        overlap = calibration_ids & evaluation_ids
        if overlap:
            raise ValueError(f"Calibration and evaluation datasets overlap by sample_id: {sorted(overlap)[:3]}")

        run_id = f"calibration-{uuid.uuid4().hex}"
        calibration_dataset_id = f"calibration-dataset-{uuid.uuid4().hex}"
        evaluation_dataset_id = f"calibration-dataset-{uuid.uuid4().hex}"
        created_at = utc_now()
        with self.connection:
            self.connection.executemany(
                "INSERT INTO calibration_datasets(dataset_id, model_id, model_version, split_id, role, content_sha256, sample_count, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (calibration_dataset_id, model_id, model_version, calibration_split_id, "calibration", calibration_hash, len(calibration_records), created_at),
                    (evaluation_dataset_id, model_id, model_version, evaluation_split_id, "evaluation", evaluation_hash, len(evaluation_records), created_at),
                ],
            )
            for dataset_id, records in ((calibration_dataset_id, calibration_records), (evaluation_dataset_id, evaluation_records)):
                rows = [
                    (
                        dataset_id,
                        hashlib_sha256(row["sample_id"]),
                        row.get("confidence"),
                        int(row["correct"]),
                        int(row["abstained"]),
                    )
                    for row in records
                ]
                self.connection.executemany(
                    "INSERT INTO calibration_samples(dataset_id, sample_id_sha256, confidence, correct, abstained) VALUES (?, ?, ?, ?, ?)",
                    rows,
                )
            self.connection.execute(
                "INSERT INTO calibration_runs(calibration_run_id, model_id, model_version, method, calibration_dataset_id, evaluation_dataset_id, fitted_parameters_json, calibration_metrics_json, evaluation_metrics_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (run_id, model_id, model_version, method, calibration_dataset_id, evaluation_dataset_id, _canonical(fitted_parameters), _canonical(calibration_metrics), _canonical(evaluation_metrics), created_at),
            )
        return run_id

    def calibration_status(self, calibration_run_id: str) -> dict[str, Any]:
        row = self.connection.execute(
            "SELECT * FROM calibration_runs WHERE calibration_run_id=?",
            (calibration_run_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown calibration run: {calibration_run_id}")
        run = dict(row)
        datasets = self.connection.execute(
            "SELECT * FROM calibration_datasets WHERE dataset_id IN (?, ?)",
            (run["calibration_dataset_id"], run["evaluation_dataset_id"]),
        ).fetchall()
        dataset_map = {dataset["role"]: dict(dataset) for dataset in datasets}
        for key in ("fitted_parameters_json", "calibration_metrics_json", "evaluation_metrics_json"):
            value = run.pop(key)
            run[key.removesuffix("_json")] = json.loads(value)
        return {"run": run, "datasets": dataset_map}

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

        transaction = self.connection if not self.connection.in_transaction else nullcontext()
        with transaction:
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

    def get_assignment(self, assignment_id: str) -> dict[str, Any]:
        row = self.connection.execute(
            "SELECT a.*, t.visible_task_json FROM annotation_assignments a "
            "JOIN annotation_tasks t ON t.task_id=a.task_id WHERE a.assignment_id=?",
            (assignment_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown assignment: {assignment_id}")
        assignment = dict(row)
        task = json.loads(assignment.pop("visible_task_json"))
        return {"assignment": assignment, "task": task}

    def submit_assignment(self, assignment_id: str, submission: dict[str, Any]) -> str:
        if not isinstance(submission, dict):
            raise ValueError("Human assignment submission must be a JSON object")
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            record = self.get_assignment(assignment_id)
            assignment = record["assignment"]
            if assignment["status"] != "assigned":
                raise ValueError(f"Assignment is not open for submission: {assignment_id}")
            if submission.get("task_id") != assignment["task_id"]:
                raise ValueError("Submission task_id does not match assignment")
            if submission.get("annotator_id") != assignment["annotator_id"]:
                raise ValueError("Submission annotator_id does not match assignment")
            if submission.get("track") != "text_grounded":
                raise ValueError("Human assignments accept only text_grounded submissions")
            annotation_id = self.submit_annotation(
                assignment["task_id"],
                assignment["annotator_id"],
                "human",
                "human",
                "text_grounded",
                submission,
                uncertainty={"status": submission.get("case_uncertainty", "insufficient_evidence"), "calibrated": False},
            )
            completed = self.connection.execute(
                "UPDATE annotation_assignments SET status='completed', completed_at=? "
                "WHERE assignment_id=? AND status='assigned'",
                (utc_now(), assignment_id),
            )
            if completed.rowcount != 1:
                raise ValueError(f"Assignment is no longer open for submission: {assignment_id}")
            self.connection.commit()
            return annotation_id
        except Exception:
            self.connection.rollback()
            raise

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
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("Adjudication source annotations must be unique")
        for source_id in source_ids:
            row = self.connection.execute("SELECT task_id FROM annotations WHERE annotation_id=?", (source_id,)).fetchone()
            if row is None:
                raise ValueError(f"Unknown source annotation: {source_id}")
            if row["task_id"] != task_id:
                raise ValueError("Source annotation belongs to another task")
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

    def assign_adjudicator(self, adjudication_task_id: str, adjudicator_id: str) -> None:
        if not adjudicator_id:
            raise ValueError("adjudicator_id is required")
        result = self.connection.execute(
            "UPDATE adjudication_tasks SET adjudicator_id=? "
            "WHERE adjudication_task_id=? AND status='pending' AND (adjudicator_id IS NULL OR adjudicator_id=?)",
            (adjudicator_id, adjudication_task_id, adjudicator_id),
        )
        if result.rowcount != 1:
            raise ValueError("Adjudication task is missing, completed, or assigned to another adjudicator")
        self.connection.commit()

    def get_adjudication_task(self, adjudication_task_id: str) -> dict[str, Any]:
        row = self.connection.execute(
            "SELECT a.*, t.visible_task_json FROM adjudication_tasks a "
            "JOIN annotation_tasks t ON t.task_id=a.task_id WHERE a.adjudication_task_id=?",
            (adjudication_task_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown adjudication task: {adjudication_task_id}")
        adjudication = dict(row)
        task = json.loads(adjudication.pop("visible_task_json"))
        source_ids = json.loads(adjudication["source_annotation_ids_json"])
        source_annotations = []
        for index, source_id in enumerate(source_ids, start=1):
            annotation = self.connection.execute(
                "SELECT content_json FROM annotations WHERE annotation_id=? AND task_id=?",
                (source_id, adjudication["task_id"]),
            ).fetchone()
            if annotation is None:
                raise ValueError(f"Adjudication source annotation is missing or belongs to another task: {source_id}")
            source_annotations.append({"source_index": index, "claims": json.loads(annotation["content_json"])})
        return {"adjudication_task": adjudication, "task": task, "source_annotations": source_annotations}

    def submit_adjudication_task(self, adjudication_task_id: str, record: dict[str, Any]) -> str:
        if not isinstance(record, dict):
            raise ValueError("Adjudication record must be a JSON object")
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            context = self.get_adjudication_task(adjudication_task_id)
            adjudication = context["adjudication_task"]
            if adjudication["status"] != "pending":
                raise ValueError(f"Adjudication task is not pending: {adjudication_task_id}")
            required = {"adjudication_id", "task_id", "source_annotation_ids", "adjudicator_id", "decision", "adjudicated_annotation", "rationale", "consensus", "created_at"}
            if not required.issubset(record):
                raise ValueError("Adjudication record is missing required fields")
            if record["task_id"] != adjudication["task_id"]:
                raise ValueError("Adjudication task_id does not match persisted task")
            source_ids = json.loads(adjudication["source_annotation_ids_json"])
            if record["source_annotation_ids"] != source_ids:
                raise ValueError("Adjudication source_annotation_ids do not match persisted task")
            adjudicator_id = record["adjudicator_id"]
            if adjudication["adjudicator_id"] and adjudicator_id != adjudication["adjudicator_id"]:
                raise ValueError("Adjudicator does not match persisted assignment")

            root = Path(__file__).resolve().parents[2]
            adjudication_schema = json.loads((root / "schemas" / "adjudication.schema.json").read_text(encoding="utf-8"))
            Draft202012Validator(adjudication_schema).validate(record)
            annotation = record["adjudicated_annotation"]
            if annotation is not None:
                submission_schema = json.loads((root / "schemas" / "human_annotation_submission.schema.json").read_text(encoding="utf-8"))
                Draft202012Validator(submission_schema).validate(annotation)
                if annotation["task_id"] != record["task_id"] or annotation["annotator_id"] != adjudicator_id:
                    raise ValueError("Adjudicated annotation task/annotator does not match adjudication record")
            review_id = self.add_adjudication(
                adjudication["task_id"], source_ids, adjudicator_id, record["decision"],
                annotation, record["rationale"], record["consensus"],
            )
            completed = self.connection.execute(
                "UPDATE adjudication_tasks SET status='completed', adjudicator_id=?, completed_at=? "
                "WHERE adjudication_task_id=? AND status='pending'",
                (adjudicator_id, utc_now(), adjudication_task_id),
            )
            if completed.rowcount != 1:
                raise ValueError(f"Adjudication task is no longer pending: {adjudication_task_id}")
            self.connection.commit()
            return review_id
        except Exception:
            self.connection.rollback()
            raise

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
        transaction = self.connection if not self.connection.in_transaction else nullcontext()
        with transaction:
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
