import json

from psychbench.cli import build_parser


def test_annotation_parser_accepts_workflow_commands():
    parser = build_parser()
    assign = parser.parse_args(["annotate", "assign", "/tmp/run", "--database", "/tmp/a.sqlite", "--annotators", "human-a", "human-b"])
    assert assign.annotate_cmd == "assign"
    assert assign.annotators == ["human-a", "human-b"]
    assignments = parser.parse_args(["annotate", "assignments", "--database", "/tmp/a.sqlite"])
    assert assignments.annotate_cmd == "assignments"
    adjudicate = parser.parse_args(["annotate", "adjudicate", "task_" + "a" * 32, "--source-annotations", "ann-1", "ann-2", "--database", "/tmp/a.sqlite"])
    assert adjudicate.annotate_cmd == "adjudicate"
    claim = parser.parse_args(["claim-evaluate", "/tmp/predicted.json", "--reference", "/tmp/reference.json", "--out", "/tmp/report.json"])
    assert claim.threshold == 0.75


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
