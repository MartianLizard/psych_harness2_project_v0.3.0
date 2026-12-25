"""Confidence calibration and abstention evaluation.

Model-reported confidence is never relabeled as calibrated probability.
Calibration methods are applicable only to held-out calibration data.
"""
from __future__ import annotations

from typing import Iterable, Any


def brier_score(labels: Iterable[int], probabilities: Iterable[float]) -> float:
    pairs = list(zip(labels, probabilities, strict=True))
    if not pairs:
        raise ValueError("Calibration data cannot be empty")
    if any(label not in (0, 1) for label, _ in pairs):
        raise ValueError("Labels must be binary 0/1")
    if any(not (0.0 <= probability <= 1.0) for _, probability in pairs):
        raise ValueError("Probabilities must be in [0,1]")
    return sum((probability - label) ** 2 for label, probability in pairs) / len(pairs)


def reliability_bins(labels: Iterable[int], probabilities: Iterable[float], bin_count: int = 10) -> dict[str, Any]:
    if bin_count < 1:
        raise ValueError("bin_count must be positive")
    pairs = list(zip(labels, probabilities, strict=True))
    if not pairs:
        raise ValueError("Calibration data cannot be empty")
    bins: list[dict[str, Any]] = []
    ece = 0.0
    for index in range(bin_count):
        low = index / bin_count
        high = (index + 1) / bin_count
        members = [(label, probability) for label, probability in pairs if (probability >= low and (probability < high or (index == bin_count - 1 and probability <= high)))]
        if not members:
            bins.append({"lower": low, "upper": high, "count": 0, "mean_probability": None, "accuracy": None})
            continue
        mean_probability = sum(probability for _, probability in members) / len(members)
        accuracy = sum(label for label, _ in members) / len(members)
        weight = len(members) / len(pairs)
        ece += weight * abs(mean_probability - accuracy)
        bins.append({"lower": low, "upper": high, "count": len(members), "mean_probability": mean_probability, "accuracy": accuracy})
    return {"expected_calibration_error": ece, "bins": bins}


def risk_coverage(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """records require: correct, confidence, abstained."""
    rows = list(records)
    if not rows:
        raise ValueError("Risk-coverage data cannot be empty")
    if any("correct" not in row or "confidence" not in row or "abstained" not in row for row in rows):
        raise ValueError("Each risk-coverage record requires correct, confidence and abstained")

    ranked = sorted((row for row in rows if not row["abstained"]), key=lambda row: row["confidence"], reverse=True)
    curve = []
    for count in range(1, len(ranked) + 1):
        subset = ranked[:count]
        coverage = count / len(rows)
        risk = 1.0 - sum(1 for row in subset if row["correct"] is True) / count
        curve.append({"coverage": coverage, "selective_risk": risk, "items": count})

    correct_abstentions = sum(row["abstained"] and row["correct"] is True for row in rows)
    incorrect_abstentions = sum(row["abstained"] and row["correct"] is False for row in rows)
    false_acceptance = sum(not row["abstained"] and row["correct"] is False for row in rows)
    return {
        "coverage": len(ranked) / len(rows),
        "selective_risk": 1.0 - sum(1 for row in ranked if row["correct"] is True) / len(ranked) if ranked else 1.0,
        "risk_coverage_curve": curve,
        "correct_abstention_count": correct_abstentions,
        "incorrect_abstention_count": incorrect_abstentions,
        "false_acceptance_count": false_acceptance,
        "abstention_count": sum(row["abstained"] for row in rows),
    }
