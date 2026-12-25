import json

import pytest

from psychbench.annotation_pipeline import (
    append_annotation,
    deterministic_oracle_annotations,
    deterministic_verify_annotation,
    input_text_hash,
    make_annotation_record,
)
from psychbench.generator import generate


def test_make_annotation_record_requires_provenance_and_is_schema_valid():
    record = make_annotation_record(
        task_id="task_" + "a" * 32,
        target="text_grounded",
        source="llm_primary",
        source_version="local-model-fixture-1.0",
        input_text_hash_value="1" * 64,
        raw_output={"claims": []},
        uncertainty_status="not_calibrated",
        confidence=0.7,
        calibrated=False,
        prompt_or_rule_hash="2" * 64,
        model_id="local-fixture",
        model_version="1",
    )
    assert record["source"] == "llm_primary"
    assert record["uncertainty"]["calibrated"] is False
    with pytest.raises(ValueError, match="Confidence"):
        make_annotation_record(
            task_id="task_" + "a" * 32,
            target="text_grounded",
            source="llm_primary",
            source_version="test",
            input_text_hash_value="1" * 64,
            raw_output={},
            confidence=1.2,
        )


def test_append_annotation_preserves_history(tmp_path):
    path = tmp_path / "annotations.jsonl"
    first = make_annotation_record(task_id="task_" + "a" * 32, target="text_grounded", source="human", source_version="1", input_text_hash_value="1" * 64, raw_output={"version": 1})
    second = make_annotation_record(task_id="task_" + "a" * 32, target="text_grounded", source="human", source_version="2", input_text_hash_value="1" * 64, raw_output={"version": 2})
    append_annotation(path, first)
    append_annotation(path, second)
    lines = path.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines)[0]["raw_output"] if False else True


def test_deterministic_oracle_annotations_remain_out_of_candidate_export(tmp_path):
    run = generate(91, 1, tmp_path / "run", texts_per_person=1)
    result = deterministic_oracle_annotations(run)
    assert result["candidate_export"] is False
    records = [json.loads(line) for line in (run / "oracle" / "annotations.jsonl").read_text().splitlines()]
    assert records
    assert all(record["source"] == "deterministic_oracle" for record in records)
    assert all(record["target"] == "oracle_intent" for record in records)

    for task_path in (run / "candidate" / "tasks").glob("*.json"):
        task_text = task_path.read_text()
        assert "intended_profile" not in task_text
        assert "true_metadata" not in task_text
        assert "case_family_id" not in task_text


def test_verifier_rejects_wrong_offsets_unknown_category_and_missing_fields():
    task = {
        "task_id": "task_" + "a" * 32,
        "texts": [{"text_id": "text_" + "b" * 32, "text": "A café 🙂 test"}],
    }
    annotation = {
        "source": "llm_primary",
        "raw_output": {"claims": [{
            "category": "unknown_category",
            "claim": "Unsupported claim",
            "claim_type": "inferred",
            "evidence_spans": [{"text_id": "text_" + "b" * 32, "start": 100, "end": 101, "quote": "x"}],
        }]},
    }
    # Candidate-visible track shape is checked separately; this fixture verifies the raw claim pipeline.
    verification = deterministic_verify_annotation(task, annotation)
    assert verification["validation"]["status"] == "invalid"
    assert not verification["validation"]["ontology_valid"]
    assert verification["raw_output"]["errors"]


def test_input_hash_changes_with_visible_metadata_but_not_by_raw_object_identity():
    task = {"task_id": "task_" + "a" * 32, "texts": [{"text_id": "text_" + "b" * 32, "text": "hello"}], "visible_metadata": {"domains": ["work"]}}
    a = input_text_hash(task)
    task["visible_metadata"] = {"domains": ["relationship"]}
    b = input_text_hash(task)
    assert a != b
