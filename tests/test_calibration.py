import pytest

from psychbench.calibration import brier_score, reliability_bins, risk_coverage


def test_perfect_calibration_brier_and_ece():
    labels = [1, 1, 0, 0]
    probabilities = [1.0, 1.0, 0.0, 0.0]
    assert brier_score(labels, probabilities) == 0.0
    report = reliability_bins(labels, probabilities, bin_count=10)
    assert report["expected_calibration_error"] == 0.0


def test_brier_rejects_invalid_labels_and_probabilities():
    with pytest.raises(ValueError, match="binary"):
        brier_score([2], [0.5])
    with pytest.raises(ValueError, match="Probabilities"):
        brier_score([1], [1.2])


def test_risk_coverage_reports_abstention_and_false_acceptance():
    records = [
        {"correct": True, "confidence": 0.9, "abstained": False},
        {"correct": False, "confidence": 0.7, "abstained": False},
        {"correct": True, "confidence": 0.5, "abstained": True},
    ]
    report = risk_coverage(records)
    assert report["coverage"] == 2 / 3
    assert report["false_acceptance_count"] == 1
    assert report["correct_abstention_count"] == 1
    assert report["risk_coverage_curve"]
