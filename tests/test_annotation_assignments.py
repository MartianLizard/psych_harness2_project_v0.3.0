import sqlite3

import pytest

from psychbench.annotation_database import AnnotationDatabase


def _task(task_id="task_" + "a" * 32):
    return {"task_id": task_id, "task_type": "single_text", "texts": [{"text_id": "text_" + "b" * 32, "text": "I feel worried today."}], "visible_metadata": {}}


def test_migration_2_preserves_v1_data_and_adds_assignments(tmp_path):
    path = tmp_path / "annotations.sqlite"
    with AnnotationDatabase(path) as db:
        db.add_task(_task())
        db.submit_annotation("task_" + "a" * 32, "human-a", "human", "human", "text_grounded", {"claims": []})
        assert db.connection.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == 5
        assert db.connection.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 1

    with sqlite3.connect(path) as reopened:
        reopened.row_factory = sqlite3.Row
        assert reopened.execute("SELECT COUNT(*) FROM annotation_assignments").fetchone()[0] == 0


def test_assignment_lookup_and_submission_bind_annotator_and_complete_task(tmp_path):
    path = tmp_path / "annotations.sqlite"
    task_id = "task_" + "a" * 32
    task = _task(task_id)
    submission = {
        "task_id": task_id,
        "track": "text_grounded",
        "annotator_id": "human-a",
        "claims": [{
            "category": "expressed_affect",
            "claim": "The speaker expresses worry.",
            "support_level": "explicit",
            "evidence_spans": [{"text_id": "text_" + "b" * 32, "start": 7, "end": 14, "quote": "worried"}],
        }],
        "case_uncertainty": "low",
    }
    with AnnotationDatabase(path) as db:
        db.add_task(task)
        assignment_id = db.create_assignment(task_id, "human-a")
        record = db.get_assignment(assignment_id)
        assert record["task"] == task
        with pytest.raises(ValueError, match="annotator_id"):
            db.submit_assignment(assignment_id, {**submission, "annotator_id": "human-b"})
        annotation_id = db.submit_assignment(assignment_id, submission)
        assert annotation_id.startswith("ann-")
        assert db.assignment_status(task_id)[0]["status"] == "completed"
        assert db.export_annotations(task_id)[0]["annotator_id"] == "human-a"


def test_assignment_is_duplicate_safe_and_resumable(tmp_path):
    path = tmp_path / "annotations.sqlite"
    with AnnotationDatabase(path) as db:
        db.add_task(_task())
        first = db.create_assignment("task_" + "a" * 32, "human-a", "batch-1", "seed-1")
        second = db.create_assignment("task_" + "a" * 32, "human-a", "batch-1", "seed-1")
        assert first == second
        status = db.assignment_status("task_" + "a" * 32)
        assert status[0]["status"] == "assigned"
        db.complete_assignment(first)
        assert db.assignment_status("task_" + "a" * 32)[0]["status"] == "completed"


def test_rejections_adjudication_tasks_and_completion_persist(tmp_path):
    path = tmp_path / "annotations.sqlite"
    with AnnotationDatabase(path) as db:
        db.add_task(_task())
        db.submit_annotation("task_" + "a" * 32, "human-a", "human", "human", "text_grounded", {"claims": []})
        db.submit_annotation("task_" + "a" * 32, "human-b", "human", "human", "text_grounded", {"claims": []})
        ids = [row["annotation_id"] for row in db.connection.execute("SELECT annotation_id FROM annotations WHERE task_id=?", ("task_" + "a" * 32,))]
        rejection = db.reject_submission("task_" + "a" * 32, "human-c", {"claims": "invalid"}, "schema_validation_failed")
        adjudication = db.create_adjudication_task("task_" + "a" * 32, ids, {"kind": "disagreement"}, "adjudicator-a")
        db.complete_adjudication_task(adjudication, "adjudicator-a")
        assert rejection.startswith("rejection-")
        assert db.adjudication_status("task_" + "a" * 32)[0]["status"] == "completed"
