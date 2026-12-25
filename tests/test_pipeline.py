import json

import pytest

from psychbench.generator import generate
from psychbench.pipeline import (
    freeze_predictions,
    leakage_audit,
    make_person_split,
    validate_annotation_for_task,
    validate_ontologies,
)


def test_ontology_crosswalk_validation_and_all_mappings_ineligible():
    result = validate_ontologies()
    assert result["profile_dimensions"] >= 7
    assert result["text_dimensions"] >= 6


def test_person_split_keeps_all_person_tasks_in_one_partition(tmp_path):
    run = generate(71, 4, tmp_path / "run", texts_per_person=2)
    manifest = make_person_split(run, "test-split-seed")
    assert manifest["strategy"] == "person_held_out"
    assert len({item["group_id"] for item in manifest["assignments"]}) == 4
    assert {item["split"] for item in manifest["assignments"]} <= {"train", "development", "locked_test"}


def test_leakage_audit_passes_clean_run_and_catches_injected_field(tmp_path):
    run = generate(72, 1, tmp_path / "run", texts_per_person=1)
    report = leakage_audit(run)
    assert report["status"] == "passed"

    task_path = next((run / "candidate" / "tasks").glob("*.json"))
    task = json.loads(task_path.read_text())
    task["case_family_id"] = "injected-private-id"
    task_path.write_text(json.dumps(task))
    report = leakage_audit(run)
    assert report["status"] == "failure"
    assert any(f["code"] == "private_field_in_candidate" for f in report["findings"])


def test_leakage_audit_catches_non_opaque_task_id(tmp_path):
    run = generate(72, 1, tmp_path / "run", texts_per_person=1, include_all_conditions=False)
    task_path = next((run / "candidate" / "tasks").glob("*.json"))
    task = json.loads(task_path.read_text())
    task["task_id"] = "task_canonical_12345"  # non-opaque, reveals canonical ID
    task_path.write_text(json.dumps(task))
    report = leakage_audit(run)
    assert report["status"] == "failure"
    assert any(f["code"] == "non_opaque_task_id" for f in report["findings"])


def test_leakage_audit_catches_generation_metadata_in_visible(tmp_path):
    run = generate(72, 1, tmp_path / "run", texts_per_person=1, include_all_conditions=False)
    task_path = next((run / "candidate" / "tasks").glob("*.json"))
    task = json.loads(task_path.read_text())
    task["visible_metadata"]["generator_version"] = "smoke-generator-0.3.0"
    task_path.write_text(json.dumps(task))
    report = leakage_audit(run)
    assert report["status"] == "failure"
    assert any(f["code"] == "generation_metadata_in_visible" for f in report["findings"])


def test_leakage_audit_catches_template_fingerprint(tmp_path):
    run = generate(42, 1, tmp_path / "run", texts_per_person=1, include_all_conditions=False)
    fingerprint = "I made a mistake and keep thinking about what might go wrong next."
    for task_path in (run / "candidate" / "tasks").glob("*.json"):
        task = json.loads(task_path.read_text())
        task["texts"][0]["text"] = fingerprint
        task_path.write_text(json.dumps(task))
    report = leakage_audit(run)
    assert report["status"] == "passed"
    fingerprints = [f for f in report["findings"] if f["code"] == "template_fingerprint"]
    assert len(fingerprints) == 2  # one per task file (text_only + contextual)


def test_annotation_offsets_validate_against_unicode_code_points():
    task = {
        "task_id": "task_" + "a" * 32,
        "texts": [{"text_id": "text_" + "b" * 32, "text": "A café 🙂 test"}],
    }
    annotation = {"task_id": task["task_id"], "track": "text_grounded", "claims": [{
        "evidence_spans": [{"text_id": "text_" + "b" * 32, "start": 2, "end": 6, "quote": "café"}]
    }]}
    validate_annotation_for_task(annotation, task)
    annotation["claims"][0]["evidence_spans"][0]["quote"] = "caf"
    with pytest.raises(ValueError, match="quote mismatch"):
        validate_annotation_for_task(annotation, task)


def test_prediction_freeze_tracks_missing_and_rejects_unknown_task(tmp_path):
    run = generate(73, 1, tmp_path / "run", texts_per_person=1, include_all_conditions=False)
    unknown = tmp_path / "unknown.json"
    unknown.write_text(json.dumps({"task_id": "task_" + "f" * 32, "claims": []}))
    with pytest.raises(ValueError, match="unknown task"):
        freeze_predictions(run, [unknown])

    report = freeze_predictions(run, [])
    assert report["scored"] is False
    assert report["prediction_task_count"] == 0
    assert report["missing_task_ids"]
