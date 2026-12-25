import pytest

from psychbench.validation import validate_prediction_for_task


def _task():
    return {
        "task_id": "task_" + "a" * 32,
        "texts": [{"text_id": "text_" + "b" * 32, "text": "I feel worried today."}],
    }


def _prediction():
    return {
        "schema_version": "1.0",
        "task_id": "task_" + "a" * 32,
        "claims": [{
            "category": "expressed_affect",
            "claim": "The speaker expresses worry.",
            "claim_type": "explicit",
            "evidence_spans": [{
                "text_id": "text_" + "b" * 32,
                "start": 7,
                "end": 14,
                "quote": "worried",
            }],
            "confidence": 0.9,
        }],
        "overall_uncertainty": "low",
    }


def test_prediction_exact_span_passes():
    validate_prediction_for_task(_prediction(), _task())


def test_prediction_rejects_mismatched_task_id():
    prediction = _prediction()
    prediction["task_id"] = "task_" + "c" * 32
    with pytest.raises(ValueError, match="task_id"):
        validate_prediction_for_task(prediction, _task())


def test_prediction_rejects_quote_not_matching_offsets():
    prediction = _prediction()
    prediction["claims"][0]["evidence_spans"][0]["quote"] = "worry"
    with pytest.raises(ValueError, match="quote"):
        validate_prediction_for_task(prediction, _task())


def test_prediction_rejects_text_id_from_another_task():
    prediction = _prediction()
    prediction["claims"][0]["evidence_spans"][0]["text_id"] = "text_" + "c" * 32
    with pytest.raises(ValueError, match="outside this task"):
        validate_prediction_for_task(prediction, _task())
