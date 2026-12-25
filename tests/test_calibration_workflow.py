import pytest

from psychbench.calibration_workflow import fit_and_evaluate_calibration


CALIBRATION = [
    {"sample_id": "cal-1", "confidence": 0.1, "correct": False, "abstained": False},
    {"sample_id": "cal-2", "confidence": 0.2, "correct": False, "abstained": False},
    {"sample_id": "cal-3", "confidence": 0.8, "correct": True, "abstained": False},
    {"sample_id": "cal-4", "confidence": 0.9, "correct": True, "abstained": False},
]
EVALUATION = [
    {"sample_id": "eval-1", "confidence": 0.15, "correct": False, "abstained": False},
    {"sample_id": "eval-2", "confidence": 0.85, "correct": True, "abstained": False},
    {"sample_id": "eval-3", "confidence": None, "correct": False, "abstained": True},
]


def test_held_out_isotonic_report_separates_calibrated_and_uncalibrated_evaluation():
    report = fit_and_evaluate_calibration(
        CALIBRATION,
        EVALUATION,
        method="isotonic_regression",
        calibration_split_id="cal-v1",
        evaluation_split_id="eval-v1",
    )
    assert report["fitted_parameters"]["calibration_split_id"] == "cal-v1"
    assert report["fitted_parameters"]["evaluation_split_id"] == "eval-v1"
    assert report["evaluation_metrics_uncalibrated"]["sample_count"] == 3
    assert report["evaluation_metrics_calibrated"]["brier_score"] == 0.0
    assert report["evaluation_metrics_calibrated"]["abstention"]["abstention_count"] == 1


def test_calibration_requires_distinct_split_ids_and_disjoint_sample_ids():
    with pytest.raises(ValueError, match="split IDs"):
        fit_and_evaluate_calibration(CALIBRATION, EVALUATION, method="isotonic_regression", calibration_split_id="same", evaluation_split_id="same")
    overlapping = [dict(EVALUATION[0], sample_id="cal-1")]
    with pytest.raises(ValueError, match="overlap"):
        fit_and_evaluate_calibration(CALIBRATION, overlapping, method="isotonic_regression", calibration_split_id="cal-v1", evaluation_split_id="eval-v1")


def test_temperature_workflow_accepts_confidence_probabilities():
    report = fit_and_evaluate_calibration(
        CALIBRATION,
        EVALUATION,
        method="temperature_scaling",
        calibration_split_id="cal-v1",
        evaluation_split_id="eval-v1",
    )
    assert report["fitted_parameters"]["temperature"] > 0
    assert report["evaluation_metrics_calibrated"]["scored_count"] == 2
