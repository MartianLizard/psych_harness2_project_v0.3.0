import json

import pytest

from jsonschema import Draft202012Validator

from psychbench.annotation_database import AnnotationDatabase


def _task():
    return {
        "task_id": "task_" + "a" * 32,
        "task_type": "single_text",
        "texts": [{"text_id": "text_" + "b" * 32, "text": "I am not afraid of the result."}],
        "visible_metadata": {},
    }


def _submission():
    return {"claims": [{
        "claim_id": "claim-1",
        "category": "concern_themes",
        "claim": "The speaker is afraid of the result.",
        "claim_type": "inferred",
        "evidence_spans": [{"text_id": "text_" + "b" * 32, "start": 5, "end": 10, "quote": "not a"}],
    }]}


def _verifier_output(abstained=False):
    return {
        "verification_status": "unsupported",
        "claim_result": "negation_error",
        "issues": ["The text explicitly negates fear."],
        "explanation": "The proposed affirmative claim reverses the explicit negation.",
        "relevant_evidence": [{"text_id": "text_" + "b" * 32, "start": 5, "end": 10, "quote": "not af"}],
        "confidence": None if abstained else 0.81,
        "verifier_model": {"model_id": "local-verifier", "model_version": "2", "provider": "llamacpp"},
        "prompt_version": "verifier-prompt-v1",
        "abstained": abstained,
    }


def test_verifier_output_schema_accepts_negation_error():
    schema = json.loads(open("schemas/verifier_output.schema.json", encoding="utf-8").read())
    Draft202012Validator(schema).validate(_verifier_output())


def test_verification_is_persisted_separately_from_primary_annotation(tmp_path):
    db_path = tmp_path / "annotations.sqlite"
    with AnnotationDatabase(db_path) as db:
        db.add_task(_task())
        annotation_id = db.submit_annotation("task_" + "a" * 32, "llm-primary", "machine", "llm_primary", "text_grounded", _submission())
        verification_id = db.add_verification(annotation_id, "llm-verifier", _verifier_output())
        row = db.connection.execute("SELECT * FROM verification_results WHERE verification_id=?", (verification_id,)).fetchone()
        assert row["verifier_model_id"] == "local-verifier"
        assert row["status"] == "unsupported"
        assert db.connection.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 1


def test_adjudication_preserves_original_and_creates_corrected_record(tmp_path):
    db_path = tmp_path / "annotations.sqlite"
    with AnnotationDatabase(db_path) as db:
        db.add_task(_task())
        original = db.submit_annotation("task_" + "a" * 32, "human-a", "human", "human", "text_grounded", _submission())
        corrected = {"claims": [{
            "claim_id": "claim-2",
            "category": "concern_themes",
            "claim": "The speaker explicitly negates fear.",
            "claim_type": "explicit",
            "evidence_spans": [{"text_id": "text_" + "b" * 32, "start": 5, "end": 15, "quote": "not afraid"}],
        }]}
        review_id = db.add_adjudication("task_" + "a" * 32, [original], "adjudicator-1", "corrected", corrected, "Negation was handled correctly", True)
        assert review_id.startswith("review-")
        assert db.connection.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 2
        review = db.connection.execute("SELECT * FROM human_reviews WHERE review_id=?", (review_id,)).fetchone()
        assert review["original_annotation_id"] == original
