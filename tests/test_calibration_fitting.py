import pytest

from psychbench.calibration_fitting import apply_isotonic, fit_isotonic, fit_temperature


def test_temperature_fit_requires_separate_splits():
    with pytest.raises(ValueError, match="separate"):
        fit_temperature([0.0, 1.0], [0, 1], calibration_split_id="same", evaluation_split_id="same")


def test_temperature_fit_records_parameters_and_split_ids():
    fit = fit_temperature([0.1, -0.2, 1.2, -1.0], [1, 0, 1, 0], calibration_split_id="calibration-v1", evaluation_split_id="evaluation-v1")
    assert fit["method"] == "temperature_scaling"
    assert fit["temperature"] > 0
    assert fit["calibration_split_id"] == "calibration-v1"
    assert fit["evaluation_split_id"] == "evaluation-v1"


def test_isotonic_fit_requires_separate_splits():
    with pytest.raises(ValueError, match="separate"):
        fit_isotonic([0.1, 0.9], [0, 1], calibration_split_id="same", evaluation_split_id="same")


def test_isotonic_fit_and_apply_is_monotonic():
    fit = fit_isotonic([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1], calibration_split_id="calibration-v1", evaluation_split_id="evaluation-v1")
    first = apply_isotonic(0.15, fit)
    second = apply_isotonic(0.85, fit)
    assert 0.0 <= first <= second <= 1.0


def test_isotonic_tied_probabilities_share_one_fitted_value():
    fit = fit_isotonic([0.5, 0.5], [0, 1], calibration_split_id="calibration-v1", evaluation_split_id="evaluation-v1")
    assert fit["thresholds"] == [0.5]
    assert fit["values"] == [0.5]
    assert apply_isotonic(0.5, fit) == 0.5
