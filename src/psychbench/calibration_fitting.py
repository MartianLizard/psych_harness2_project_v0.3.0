"""Held-out calibration fitting for binary correctness probabilities."""
from __future__ import annotations

from bisect import bisect_left
from math import exp, log
from typing import Iterable, Any


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + exp(-value))
    exponent = exp(value)
    return exponent / (1.0 + exponent)


def temperature_scale(logits: Iterable[float], temperature: float) -> list[float]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return [_sigmoid(logit / temperature) for logit in logits]


def fit_temperature(logits: Iterable[float], labels: Iterable[int], *, calibration_split_id: str, evaluation_split_id: str) -> dict[str, Any]:
    if calibration_split_id == evaluation_split_id:
        raise ValueError("Calibration and evaluation splits must be separate")
    logits = list(logits)
    labels = list(labels)
    if len(logits) != len(labels) or not logits:
        raise ValueError("logits and labels must be non-empty and the same length")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("labels must be binary")

    best_temperature = 1.0
    best_loss = float("inf")
    for index in range(1, 201):
        temperature = index / 20.0
        loss = 0.0
        for label, logit in zip(labels, logits):
            probability = _sigmoid(logit / temperature)
            loss -= label * log(max(probability, 1e-12))
            loss -= (1 - label) * log(max(1.0 - probability, 1e-12))
        if loss < best_loss:
            best_loss = loss
            best_temperature = temperature
    return {
        "method": "temperature_scaling",
        "temperature": best_temperature,
        "log_loss": best_loss,
        "calibration_split_id": calibration_split_id,
        "evaluation_split_id": evaluation_split_id,
        "parameters": {"temperature": best_temperature},
        "sample_count": len(labels),
    }


def fit_isotonic(probabilities: Iterable[float], labels: Iterable[int], *, calibration_split_id: str, evaluation_split_id: str) -> dict[str, Any]:
    if calibration_split_id == evaluation_split_id:
        raise ValueError("Calibration and evaluation splits must be separate")
    pairs = sorted(zip(probabilities, labels, strict=True), key=lambda pair: pair[0])
    if not pairs:
        raise ValueError("calibration data cannot be empty")
    if any(label not in (0, 1) for _, label in pairs):
        raise ValueError("labels must be binary")
    if any(not (0.0 <= probability <= 1.0) for probability, _ in pairs):
        raise ValueError("Probabilities must be in [0,1]")

    # Pool equal predictors first: tied inputs must receive the same fitted value.
    blocks: list[list[float]] = []  # [lower x, upper x, count, positive labels]
    for probability, label in pairs:
        if blocks and probability == blocks[-1][1]:
            blocks[-1][2] += 1
            blocks[-1][3] += label
        else:
            blocks.append([probability, probability, 1, label])

    # Pool adjacent violators, preserving each block's observation weight.
    index = 0
    while index < len(blocks) - 1:
        left_mean = blocks[index][3] / blocks[index][2]
        right_mean = blocks[index + 1][3] / blocks[index + 1][2]
        if left_mean > right_mean:
            left, right = blocks[index], blocks[index + 1]
            blocks[index:index + 2] = [[left[0], right[1], left[2] + right[2], left[3] + right[3]]]
            index = max(0, index - 1)
        else:
            index += 1

    thresholds = [block[1] for block in blocks]
    values = [block[3] / block[2] for block in blocks]

    return {
        "method": "isotonic_regression",
        "thresholds": thresholds,
        "values": values,
        "calibration_split_id": calibration_split_id,
        "evaluation_split_id": evaluation_split_id,
        "parameters": {"thresholds": thresholds, "values": values},
        "sample_count": len(pairs),
    }


def apply_isotonic(probability: float, fit: dict[str, Any]) -> float:
    thresholds = fit["thresholds"]
    values = fit["values"]
    index = bisect_left(thresholds, probability)
    if index >= len(values):
        return values[-1]
    return values[index]
