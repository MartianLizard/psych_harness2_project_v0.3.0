import json

import pytest

from psychbench.cli import build_parser


def test_annotation_parser_accepts_workflow_commands():
    parser = build_parser()
    assign = parser.parse_args(["annotate", "assign", "/tmp/run", "--database", "/tmp/a.sqlite", "--annotators", "human-a", "human-b"])
    assert assign.annotate_cmd == "assign"
    assert assign.annotators == ["human-a", "human-b"]
    assignments = parser.parse_args(["annotate", "assignments", "--database", "/tmp/a.sqlite"])
    assert assignments.annotate_cmd == "assignments"
    export = parser.parse_args(["annotate", "export", "/tmp/run", "--database", "/tmp/a.sqlite", "--annotator-id", "human-a", "--out", "/tmp/assignments.json"])
    assert export.annotator_id == "human-a"
    submit = parser.parse_args(["annotate", "submit-assignment", "assignment-1", "/tmp/annotation.json", "--database", "/tmp/a.sqlite"])
    assert submit.annotate_cmd == "submit-assignment"
    adjudicate = parser.parse_args(["annotate", "adjudicate", "task_" + "a" * 32, "--source-annotations", "ann-1", "ann-2", "--database", "/tmp/a.sqlite"])
    assert adjudicate.annotate_cmd == "adjudicate"
    adjudication_export = parser.parse_args(["annotate", "adjudication-export", "adjudication-task-1", "--database", "/tmp/a.sqlite", "--adjudicator-id", "expert-a", "--out", "/tmp/adjudication.json"])
    assert adjudication_export.annotate_cmd == "adjudication-export"
    adjudication_submit = parser.parse_args(["annotate", "adjudication-submit", "adjudication-task-1", "/tmp/adjudication.json", "--database", "/tmp/a.sqlite"])
    assert adjudication_submit.annotate_cmd == "adjudication-submit"
    claim = parser.parse_args(["claim-evaluate", "/tmp/predicted.json", "--reference", "/tmp/reference.json", "--out", "/tmp/report.json"])
    assert claim.threshold == 0.75
    calibration = parser.parse_args([
        "calibration-fit", "/tmp/calibration.json", "/tmp/evaluation.json",
        "--database", "/tmp/a.sqlite", "--model-id", "local-model", "--model-version", "v1",
        "--method", "isotonic_regression", "--calibration-split-id", "cal-v1",
        "--evaluation-split-id", "eval-v1", "--out", "/tmp/calibration-report.json",
    ])
    assert calibration.method == "isotonic_regression"
    calibration_status = parser.parse_args(["calibration-status", "calibration-1", "--database", "/tmp/a.sqlite"])
    assert calibration_status.calibration_run_id == "calibration-1"


def test_submit_and_status_round_trip(tmp_path):
    from psychbench.annotation_database import AnnotationDatabase

    task_id = "task_" + "a" * 32
    task = {"task_id": task_id, "task_type": "single_text", "texts": [{"text_id": "text_" + "b" * 32, "text": "I feel worried today."}], "visible_metadata": {}}
    db_path = tmp_path / "annotations.sqlite"
    submission = {
        "task_id": task_id,
        "annotator_id": "human-a",
        "annotator_type": "human",
        "annotation_source": "human",
        "target": "text_grounded",
        "raw_submission": {"claims": [{
            "claim_id": "claim-1",
            "category": "expressed_affect",
            "claim": "The speaker expresses worry.",
            "claim_type": "explicit",
            "evidence_spans": [{"text_id": "text_" + "b" * 32, "start": 7, "end": 14, "quote": "worried"}],
        }]},
    }
    with AnnotationDatabase(db_path) as db:
        db.add_task(task)
        annotation_id = db.submit_annotation(task_id, "human-a", "human", "human", "text_grounded", submission["raw_submission"])
        status = db.status(task_id)
        assert len(status["annotations"]) == 1
        assert status["annotations"][0]["annotation_id"] == annotation_id


def test_assignment_export_is_scoped_and_submission_completes_assignment(tmp_path, monkeypatch, capsys):
    from psychbench.annotation_database import AnnotationDatabase
    from psychbench.cli import main

    run_path = tmp_path / "run"
    tasks_dir = run_path / "candidate" / "tasks"
    tasks_dir.mkdir(parents=True)
    task_a = {"task_id": "task_" + "a" * 32, "task_type": "single_text", "texts": [{"text_id": "text_" + "b" * 32, "text": "I feel worried today."}], "visible_metadata": {}, "instruction": "Annotate only the visible text."}
    task_b = {"task_id": "task_" + "c" * 32, "task_type": "single_text", "texts": [{"text_id": "text_" + "d" * 32, "text": "I feel calm today."}], "visible_metadata": {}, "instruction": "Annotate only the visible text."}
    (tasks_dir / "a.json").write_text(json.dumps(task_a), encoding="utf-8")
    (tasks_dir / "b.json").write_text(json.dumps(task_b), encoding="utf-8")
    database_path = tmp_path / "annotations.sqlite"
    with AnnotationDatabase(database_path) as db:
        db.add_task(task_a)
        db.add_task(task_b)
        assignment_a = db.create_assignment(task_a["task_id"], "human-a")
        assignment_b = db.create_assignment(task_b["task_id"], "human-b")

    export_path = tmp_path / "human-a.json"
    monkeypatch.setattr("sys.argv", [
        "psychbench", "annotate", "export", str(run_path), "--database", str(database_path),
        "--annotator-id", "human-a", "--out", str(export_path),
    ])
    main()
    capsys.readouterr()
    exported = json.loads(export_path.read_text(encoding="utf-8"))
    assert [item["assignment_id"] for item in exported["assignments"]] == [assignment_a]
    assert exported["assignments"][0]["candidate_visible_task"]["task_id"] == task_a["task_id"]

    submission = {
        "task_id": task_a["task_id"],
        "track": "text_grounded",
        "annotator_id": "human-a",
        "claims": [{
            "category": "expressed_affect",
            "claim": "The speaker expresses worry.",
            "support_level": "explicit",
            "evidence_spans": [{"text_id": task_a["texts"][0]["text_id"], "start": 7, "end": 14, "quote": "worried"}],
        }],
        "case_uncertainty": "low",
    }
    submission_path = tmp_path / "submission.json"
    submission_path.write_text(json.dumps(submission), encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "psychbench", "annotate", "submit-assignment", assignment_a, str(submission_path),
        "--database", str(database_path),
    ])
    main()
    capsys.readouterr()

    with AnnotationDatabase(database_path) as db:
        assert db.assignment_status(task_a["task_id"])[0]["status"] == "completed"
        annotations = db.export_annotations(task_a["task_id"])
        assert len(annotations) == 1
        assert annotations[0]["annotator_id"] == "human-a"
        assert annotations[0]["annotator_type"] == "human"

    invalid_path = tmp_path / "invalid-submission.json"
    invalid_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "psychbench", "annotate", "submit-assignment", assignment_b, str(invalid_path),
        "--database", str(database_path),
    ])
    with pytest.raises(ValueError, match="Invalid human annotation submission"):
        main()
    with AnnotationDatabase(database_path) as db:
        assert db.connection.execute("SELECT COUNT(*) FROM submission_rejections").fetchone()[0] == 1


def test_calibration_report_keeps_labels_aligned_when_confidence_is_missing(tmp_path, monkeypatch, capsys):
    from psychbench.cli import main

    records_path = tmp_path / "calibration-records.json"
    records_path.write_text(json.dumps([
        {"correct": False, "confidence": None, "abstained": True},
        {"correct": True, "confidence": 0.9, "abstained": False},
    ]), encoding="utf-8")
    output_path = tmp_path / "calibration-report.json"
    monkeypatch.setattr("sys.argv", [
        "psychbench", "calibration-report", str(records_path), "--out", str(output_path),
    ])
    main()
    capsys.readouterr()
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["brier_score"] == pytest.approx(0.01)
    assert report["reliability"]["expected_calibration_error"] == pytest.approx(0.1)


def test_adjudication_export_and_submission_complete_persisted_task(tmp_path, monkeypatch, capsys):
    from psychbench.annotation_database import AnnotationDatabase
    from psychbench.cli import main

    task_id = "task_" + "a" * 32
    task = {"task_id": task_id, "task_type": "single_text", "texts": [{"text_id": "text_" + "b" * 32, "text": "I feel worried today."}], "visible_metadata": {}}
    database_path = tmp_path / "annotations.sqlite"
    with AnnotationDatabase(database_path) as db:
        db.add_task(task)
        first = db.submit_annotation(task_id, "human-a", "human", "human", "text_grounded", {"claims": [{"claim": "first reading"}]})
        second = db.submit_annotation(task_id, "human-b", "human", "human", "text_grounded", {"claims": [{"claim": "second reading"}]})
        adjudication_task_id = db.create_adjudication_task(task_id, [first, second], {"kind": "disagreement"}, "expert-a")

    export_path = tmp_path / "adjudication-export.json"
    monkeypatch.setattr("sys.argv", [
        "psychbench", "annotate", "adjudication-export", adjudication_task_id,
        "--database", str(database_path), "--out", str(export_path),
    ])
    main()
    capsys.readouterr()
    exported = json.loads(export_path.read_text(encoding="utf-8"))
    assert exported["candidate_visible_task"]["task_id"] == task_id
    assert [source["source_index"] for source in exported["source_annotations"]] == [1, 2]
    assert all("annotator_id" not in source for source in exported["source_annotations"])

    record = exported["record_template"]
    record["decision"] = "corrected"
    record["adjudicated_annotation"] = {
        "task_id": task_id,
        "track": "text_grounded",
        "annotator_id": "expert-a",
        "claims": [],
        "case_uncertainty": "high",
    }
    record["rationale"] = "Both readings remain plausible from the visible evidence."
    record["consensus"] = True
    record_path = tmp_path / "adjudication-record.json"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "psychbench", "annotate", "adjudication-submit", adjudication_task_id,
        str(record_path), "--database", str(database_path),
    ])
    main()
    capsys.readouterr()

    with AnnotationDatabase(database_path) as db:
        assert db.adjudication_status(task_id)[0]["status"] == "completed"
        review = db.connection.execute("SELECT decision, corrected_annotation_id FROM human_reviews").fetchone()
        assert review["decision"] == "corrected"
        assert review["corrected_annotation_id"]


def test_calibration_fit_cli_persists_datasets_parameters_and_held_out_report(tmp_path, monkeypatch, capsys):
    from psychbench.annotation_database import AnnotationDatabase
    from psychbench.cli import main

    calibration_records = [
        {"sample_id": "cal-1", "confidence": 0.1, "correct": False, "abstained": False},
        {"sample_id": "cal-2", "confidence": 0.2, "correct": False, "abstained": False},
        {"sample_id": "cal-3", "confidence": 0.8, "correct": True, "abstained": False},
        {"sample_id": "cal-4", "confidence": 0.9, "correct": True, "abstained": False},
    ]
    evaluation_records = [
        {"sample_id": "eval-1", "confidence": 0.15, "correct": False, "abstained": False},
        {"sample_id": "eval-2", "confidence": 0.85, "correct": True, "abstained": False},
    ]
    calibration_path = tmp_path / "calibration.json"
    evaluation_path = tmp_path / "evaluation.json"
    calibration_path.write_text(json.dumps(calibration_records), encoding="utf-8")
    evaluation_path.write_text(json.dumps(evaluation_records), encoding="utf-8")
    database_path = tmp_path / "annotations.sqlite"
    output_path = tmp_path / "calibration-report.json"
    monkeypatch.setattr("sys.argv", [
        "psychbench", "calibration-fit", str(calibration_path), str(evaluation_path),
        "--database", str(database_path), "--model-id", "local-model", "--model-version", "v1",
        "--method", "isotonic_regression", "--calibration-split-id", "cal-v1",
        "--evaluation-split-id", "eval-v1", "--out", str(output_path),
    ])
    main()
    capsys.readouterr()
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["evaluation_metrics_calibrated"]["brier_score"] == 0.0
    with AnnotationDatabase(database_path) as db:
        persisted = db.calibration_status(report["calibration_run_id"])
        counts = db.connection.execute("SELECT COUNT(*) FROM calibration_samples").fetchone()[0]
    assert persisted["run"]["model_id"] == "local-model"
    assert persisted["datasets"]["calibration"]["split_id"] == "cal-v1"
    assert persisted["datasets"]["evaluation"]["split_id"] == "eval-v1"
    assert counts == len(calibration_records) + len(evaluation_records)


def test_reliability_report_cli_reports_all_metrics(tmp_path, monkeypatch, capsys):
    from psychbench.cli import main

    payload = {
        "ratings": [
            ["yes", "yes", "yes"],
            ["no", "no", "no"],
            ["yes", "yes", None],
        ],
        "categories": ["no", "yes"],
    }
    payload_path = tmp_path / "ratings.json"
    payload_path.write_text(json.dumps(payload))
    output_path = tmp_path / "reliability-report.json"
    monkeypatch.setattr("sys.argv", [
        "psychbench", "reliability-report", str(payload_path), "--out", str(output_path),
    ])
    main()
    capsys.readouterr()
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert "percent_agreement" in report
    assert "fleiss_kappa" in report
    assert "krippendorff_alpha_nominal" in report
    assert "krippendorff_alpha_ordinal" in report
    assert report["krippendorff_alpha_nominal"]["alpha"] == 1.0
    assert report["krippendorff_alpha_ordinal"]["alpha"] == 1.0
