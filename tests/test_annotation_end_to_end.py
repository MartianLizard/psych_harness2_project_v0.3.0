import json

from psychbench.annotation_database import AnnotationDatabase
from psychbench.calibration import risk_coverage
from psychbench.generator import generate
from psychbench.pipeline_evaluation import full_pipeline_report
from psychbench.reliability import cohen_kappa


def test_offline_annotation_end_to_end_workflow(tmp_path):
    run = generate(101, 1, tmp_path / "run", texts_per_person=1)
    task_path = next((run / "candidate" / "tasks").glob("*.json"))
    task = json.loads(task_path.read_text())

    db_path = tmp_path / "annotations.sqlite"
    submission = {"claims": [{
        "claim_id": "claim-1",
        "category": "expressed_affect",
        "claim": "The speaker expresses an affect.",
        "claim_type": "explicit",
        "modality": "asserted",
        "temporal_scope": "current_event",
        "evidence_spans": [{
            "text_id": task["texts"][0]["text_id"],
            "start": 0,
            "end": 1,
            "quote": task["texts"][0]["text"][:1],
        }],
    }]}

    with AnnotationDatabase(db_path) as db:
        db.add_task(task)
        original = db.submit_annotation(task["task_id"], "human-a", "human", "human", "text_grounded", submission)
        db.submit_annotation(task["task_id"], "human-b", "human", "human", "text_grounded", submission)
        corrected = db.submit_annotation(task["task_id"], "adjudicator", "human_adjudicator", "adjudication", "text_grounded", submission)
        review_id = db.add_adjudication(task["task_id"], [original, corrected], "adjudicator", "accepted", None, "Independent annotations agreed", True)
        status = db.status(task["task_id"])

    assert len(status["annotations"]) == 3
    assert review_id.startswith("review-")
    assert cohen_kappa(["yes", "yes"], ["yes", "yes"])["kappa"] == 1.0

    abstention = risk_coverage([
        {"correct": True, "confidence": 0.9, "abstained": False},
        {"correct": True, "confidence": None, "abstained": True},
    ])
    assert abstention["abstention_count"] == 1

    report = full_pipeline_report(submission["claims"], submission["claims"], submission["claims"])
    assert report["source_separation"]["machine_result_count"] == 1


def test_annotation_database_never_contains_oracle_profile_fields(tmp_path):
    db_path = tmp_path / "annotations.sqlite"
    task = {"task_id": "task_" + "a" * 32, "task_type": "single_text", "texts": [{"text_id": "text_" + "b" * 32, "text": "Neutral text"}], "visible_metadata": {}}
    with AnnotationDatabase(db_path) as db:
        db.add_task(task)
        db.submit_annotation(task["task_id"], "human-a", "human", "human", "text_grounded", {"claims": []})
        rows = db.connection.execute("SELECT visible_task_json FROM annotation_tasks").fetchall()
    serialized = "\n".join(row[0] for row in rows)
    for forbidden in ("person_id", "profile", "generation_intent", "seed", "case_family_id", "condition"):
        assert forbidden not in serialized
