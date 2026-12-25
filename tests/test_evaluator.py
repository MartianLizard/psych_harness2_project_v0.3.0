import pytest

from psychbench.evaluator import score_a_offline, span_overlap


def _task(task_id="task_" + "a" * 32):
    return {
        "schema_version": "1.0",
        "task_id": task_id,
        "task_type": "single_text",
        "texts": [{"text_id": "text_" + "b" * 32, "text": "I feel worried today."}],
        "visible_metadata": {},
        "language": "en",
        "instruction": "Analyze the text.",
    }


def _prediction():
    return {
        "schema_version": "1.0",
        "task_id": "task_" + "a" * 32,
        "claims": [{
            "category": "expressed_affect",
            "claim": "The speaker expresses worry.",
            "claim_type": "explicit",
            "evidence_spans": [{"text_id": "text_" + "b" * 32, "start": 7, "end": 14, "quote": "worried"}],
            "confidence": 0.9,
        }],
        "overall_uncertainty": "low",
    }


def _annotation(track="text_grounded"):
    return {
        "annotation_id": "ann-1",
        "task_id": "task_" + "a" * 32,
        "track": track,
        "annotator_id": "rater-1",
        "claims": [{
            "category": "expressed_affect",
            "claim": "The speaker expresses worry.",
            "support_level": "explicit",
            "evidence_spans": [{"text_id": "text_" + "b" * 32, "start": 7, "end": 14, "quote": "worried"}],
            "confidence": 0.9,
        }],
        "case_uncertainty": "low",
    }


def test_score_a_requires_human_annotation_references():
    with pytest.raises(ValueError, match="without text-grounded"):
        score_a_offline({"task_" + "a" * 32: _task()}, {}, {}, experiment_id="fixture")


def test_score_a_scores_exact_human_fixture_and_rejects_profile_track():
    task_id = "task_" + "a" * 32
    report = score_a_offline({task_id: _task(task_id)}, {task_id: _prediction()}, {task_id: [_annotation()]}, experiment_id="fixture")
    assert report["scored"] is True
    assert report["score_families"]["A_text_grounded"]["macro_f1"] == 1.0
    assert report["score_families"]["A_text_grounded"]["unsupported_inference_rate"] == 0.0

    with pytest.raises(ValueError, match="text_grounded"):
        score_a_offline({task_id: _task(task_id)}, {task_id: _prediction()}, {task_id: [_annotation("profile_realization")]}, experiment_id="fixture")


def test_score_a_missing_prediction_stays_in_coverage_denominator():
    task_id = "task_" + "a" * 32
    report = score_a_offline({task_id: _task(task_id)}, {}, {task_id: [_annotation()]}, experiment_id="fixture")
    a = report["score_families"]["A_text_grounded"]
    assert a["task_count"] == 1
    assert a["missing_prediction_count"] == 1
    assert a["coverage"] == 0.0


def test_score_a_flags_unsupported_claim_and_boundary_violation():
    task_id = "task_" + "a" * 32
    prediction = _prediction()
    prediction["claims"][0]["claim"] = "The author has depression."
    report = score_a_offline({task_id: _task(task_id)}, {task_id: prediction}, {task_id: [_annotation()]}, experiment_id="fixture")
    a = report["score_families"]["A_text_grounded"]
    assert a["unsupported_inference_rate"] == 1.0
    assert a["critical_boundary_violations"]


def test_relaxed_span_overlap_requires_same_task_text():
    assert span_overlap(
        {"text_id": "text_" + "b" * 32, "start": 7, "end": 14},
        {"text_id": "text_" + "b" * 32, "start": 10, "end": 16},
    ) > 0
    assert span_overlap(
        {"text_id": "text_" + "b" * 32, "start": 7, "end": 14},
        {"text_id": "text_" + "c" * 32, "start": 7, "end": 14},
    ) == 0
