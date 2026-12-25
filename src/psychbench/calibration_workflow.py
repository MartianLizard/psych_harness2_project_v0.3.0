"""Held-out calibration fitting, evaluation and provenance persistence helpers."""
from __future__ import annotations

from math import log
from typing import Any, Sequence

from .calibration import brier_score, reliability_bins, risk_coverage
from .calibration_fitting import apply_isotonic, fit_isotonic, fit_temperature, temperature_scale


def _validate_records(records: Sequence[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    if not isinstance(records, list) or not records:
        raise ValueError(f"{name} records must be a non-empty list")
    validated = []
    seen: set[str] = set()
    for row in records:
        if not isinstance(row, dict):
            raise ValueError(f"Each {name} record must be a JSON object")
        sample_id = row.get("sample_id")
        confidence = row.get("confidence")
        correct = row.get("correct")
        abstained = row.get("abstained")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"Each {name} record requires a non-empty sample_id")
        if sample_id in seen:
            raise ValueError(f"Duplicate sample_id in {name} records: {sample_id}")
        seen.add(sample_id)
        if not isinstance(correct, bool) or not isinstance(abstained, bool):
            raise ValueError(f"{name} correct and abstained fields must be booleans")
        if confidence is None:
            if not abstained:
                raise ValueError(f"Non-abstained {name} records require confidence")
        elif isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0.0 <= confidence <= 1.0:
            raise ValueError(f"{name} confidence must be null or a number in [0,1]")
        validated.append({
            "sample_id": sample_id,
            "confidence": confidence,
            "correct": correct,
            "abstained": abstained,
        })
    return validated


def _logit(probability: float) -> float:
    epsilon = 1e-12
    bounded = min(max(probability, epsilon), 1.0 - epsilon)
    return log(bounded / (1.0 - bounded))


def _metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    scored = [row for row in records if row["confidence"] is not None]
    labels = [int(row["correct"]) for row in scored]
    probabilities = [row["confidence"] for row in scored]
    return {
        "sample_count": len(records),
        "scored_count": len(scored),
        "brier_score": brier_score(labels, probabilities) if scored else None,
        "reliability": reliability_bins(labels, probabilities) if scored else {
            "expected_calibration_error": None,
            "bins": [],
        },
        "abstention": risk_coverage(records),
    }


def fit_and_evaluate_calibration(
    calibration_records: Sequence[dict[str, Any]],
    evaluation_records: Sequence[dict[str, Any]],
    *,
    method: str,
    calibration_split_id: str,
    evaluation_split_id: str,
) -> dict[str, Any]:
    if not calibration_split_id or not evaluation_split_id or calibration_split_id == evaluation_split_id:
        raise ValueError("Calibration and evaluation split IDs must be non-empty and distinct")
    calibration_records = _validate_records(calibration_records, "calibration")
    evaluation_records = _validate_records(evaluation_records, "evaluation")
    overlap = {row["sample_id"] for row in calibration_records} & {row["sample_id"] for row in evaluation_records}
    if overlap:
        raise ValueError(f"Calibration and evaluation records overlap by sample_id: {sorted(overlap)[:3]}")

    fit_rows = [row for row in calibration_records if row["confidence"] is not None]
    if not fit_rows:
        raise ValueError("Calibration set contains no non-abstained confidence values")
    calibration_labels = [int(row["correct"]) for row in fit_rows]
    calibration_probabilities = [row["confidence"] for row in fit_rows]

    if method == "temperature_scaling":
        fit = fit_temperature(
            [_logit(probability) for probability in calibration_probabilities],
            calibration_labels,
            calibration_split_id=calibration_split_id,
            evaluation_split_id=evaluation_split_id,
        )
        def apply(probability: float) -> float:
            return temperature_scale([_logit(probability)], fit["temperature"])[0]

    elif method == "isotonic_regression":
        fit = fit_isotonic(
            calibration_probabilities,
            calibration_labels,
            calibration_split_id=calibration_split_id,
            evaluation_split_id=evaluation_split_id,
        )
        def apply(probability: float) -> float:
            return apply_isotonic(probability, fit)

    else:
        raise ValueError("method must be temperature_scaling or isotonic_regression")

    calibrated_calibration_records = [
        {**row, "confidence": apply(row["confidence"])} if row["confidence"] is not None else dict(row)
        for row in calibration_records
    ]
    calibrated_evaluation_records = [
        {**row, "confidence": apply(row["confidence"])} if row["confidence"] is not None else dict(row)
        for row in evaluation_records
    ]
    fit_parameters = {
        **fit["parameters"],
        "calibration_split_id": calibration_split_id,
        "evaluation_split_id": evaluation_split_id,
        "fit_sample_count": len(fit_rows),
        "fit_log_loss": fit.get("log_loss"),
    }
    return {
        "method": method,
        "calibration_split_id": calibration_split_id,
        "evaluation_split_id": evaluation_split_id,
        "fitted_parameters": fit_parameters,
        "calibration_metrics_in_sample": _metrics(calibrated_calibration_records),
        "evaluation_metrics_uncalibrated": _metrics(evaluation_records),
        "evaluation_metrics_calibrated": _metrics(calibrated_evaluation_records),
        "calibration_sample_count": len(calibration_records),
        "evaluation_sample_count": len(evaluation_records),
    }
