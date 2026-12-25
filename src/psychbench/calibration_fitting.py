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

    # Pool adjacent violators for isotonic regression of binary means.
    blocks: list[list[tuple[float, int]]] = [[pair] for pair in pairs]
    while True:
        merged = False
        index = 0
        while index < len(blocks) - 1:
            left_mean = sum(label for _, label in blocks[index]) / len(blocks[index])
            right_mean = sum(label for _, label in blocks[index + 1]) / len(blocks[index + 1])
            if left_mean > right_mean:
                blocks[index:index + 2] = [blocks[index] + blocks[index + 1]]
                merged = True
                index = 0
            else:
                index += 1
        if not merged:
            break

    thresholds: list[float] = []
    values: list[float] = []
    for block in blocks:
        thresholds.append(max(probability for probability, _ in block))
        values.append(sum(label for _, label in block) / len(block))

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
