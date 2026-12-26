import json
import sqlite3

import pytest

from psychbench.annotation_database import AnnotationDatabase, MIGRATIONS


def _task(task_id="task_" + "a" * 32):
    return {
        "task_id": task_id,
        "task_type": "single_text",
        "texts": [{"text_id": "text_" + "b" * 32, "text": "I feel worried today."}],
        "visible_metadata": {},
    }


def _submission():
    return {
        "claims": [{
            "claim_id": "claim-1",
            "category": "expressed_affect",
            "claim": "The speaker expresses worry.",
            "claim_type": "explicit",
            "evidence_spans": [{"text_id": "text_" + "b" * 32, "start": 7, "end": 14, "quote": "worried"}],
        }],
    }


def test_database_initializes_migrates_and_enforces_foreign_keys(tmp_path):
    db_path = tmp_path / "annotations.sqlite"
    with AnnotationDatabase(db_path) as db:
        run_id = db.create_run("human-pilot", {"batch": 1}, {"primary": None}, {"prompt": "1"})
        db.add_task(_task())
        annotation_id = db.submit_annotation("task_" + "a" * 32, "human-1", "human", "human", "text_grounded", _submission(), run_id=run_id)
        assert annotation_id.startswith("ann-")
        fk_errors = db.connection.execute("PRAGMA foreign_key_check").fetchall()
        assert fk_errors == []

    with sqlite3.connect(db_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0] == 6
        assert connection.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 1


def test_schema_v3_database_migrates_forward_without_losing_batch_rows(tmp_path):
    db_path = tmp_path / "legacy-v3.sqlite"
    connection = sqlite3.connect(db_path)
    for version in range(1, 4):
        connection.executescript(MIGRATIONS[version])
        connection.execute("INSERT INTO schema_migrations(version, applied_at) VALUES (?, 'legacy')", (version,))
        connection.commit()
    connection.execute(
        "INSERT INTO model_batch_runs(batch_run_id, run_type, primary_model_json, verifier_model_json, prompt_version, configuration_hash, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("batch-existing", "primary", "{}", None, "p1", "hash", "completed", "legacy"),
    )
    connection.commit()
    connection.close()

    with AnnotationDatabase(db_path) as db:
        assert db.connection.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == 6
        assert db.connection.execute("SELECT COUNT(*) FROM model_batch_runs WHERE batch_run_id='batch-existing'").fetchone()[0] == 1
        assert db.connection.execute("SELECT COUNT(*) FROM calibration_runs").fetchone()[0] == 0


def test_corrections_are_versions_not_overwrites(tmp_path):
    db_path = tmp_path / "annotations.sqlite"
    with AnnotationDatabase(db_path) as db:
        db.add_task(_task())
        first = db.submit_annotation("task_" + "a" * 32, "human-1", "human", "human", "text_grounded", _submission())
        corrected = json.loads(json.dumps(_submission()))
        corrected["claims"][0]["claim"] = "The speaker describes worry."
        second = db.submit_annotation("task_" + "a" * 32, "human-1", "human", "human", "text_grounded", corrected)
        assert first != second
        status = db.status("task_" + "a" * 32)
        assert len(status["annotations"]) == 2
        assert {row["annotation_version"] for row in status["annotations"]} == {1, 2}


def test_invalid_span_and_unknown_task_are_rejected(tmp_path):
    with AnnotationDatabase(tmp_path / "annotations.sqlite") as db:
        db.add_task(_task())
        bad = _submission()
        bad["claims"][0]["evidence_spans"][0]["quote"] = "wrong"
        with pytest.raises(ValueError, match="quote mismatch"):
            db.submit_annotation("task_" + "a" * 32, "human-1", "human", "human", "text_grounded", bad)
        with pytest.raises(ValueError, match="Unknown annotation task"):
            db.submit_annotation("task_" + "f" * 32, "human-1", "human", "human", "text_grounded", _submission())


def test_export_and_backup_survive_reopen(tmp_path):
    db_path = tmp_path / "annotations.sqlite"
    backup_path = tmp_path / "backup.sqlite"
    with AnnotationDatabase(db_path) as db:
        db.add_task(_task())
        db.submit_annotation("task_" + "a" * 32, "human-1", "human", "human", "text_grounded", _submission())
        exported = db.export_annotations()
        db.backup(backup_path)
        assert len(exported) == 1

    with AnnotationDatabase(db_path) as reopened:
        assert len(reopened.export_annotations()) == 1
    with sqlite3.connect(backup_path) as backup:
        assert backup.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 1
