"""Per-model, per-label calibration of yes scores, fitted on ``dev`` only."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .calibration import brier_score, reliability_bins
from .calibration_fitting import apply_isotonic, fit_isotonic
from .decision_pipeline import QuestionSet

MINIMUM_PER_CLASS = 50


def auroc(scores: Sequence[float], actual: Sequence[bool]) -> float | None:
    """Chance that a true case scores above a false one; ties count half."""
    positives = sum(actual)
    negatives = len(actual) - positives
    if not positives or not negatives:
        return None
    ranked = sorted(zip(scores, actual, strict=True), key=lambda pair: pair[0])
    total, index = 0.0, 0
    while index < len(ranked):
        end = index
        while end < len(ranked) and ranked[end][0] == ranked[index][0]:
            end += 1
        average_rank = (index + 1 + end) / 2
        total += average_rank * sum(true for _, true in ranked[index:end])
        index = end
    return (total - positives * (positives + 1) / 2) / (positives * negatives)


def quality(scores: Sequence[float], actual: Sequence[bool]) -> dict[str, Any] | None:
    if not scores:
        return None
    truth = [int(value) for value in actual]
    bins = reliability_bins(truth, scores)
    return {
        "brier": brier_score(truth, scores),
        "expected_calibration_error": bins["expected_calibration_error"],
        # The table behind a reliability diagram.
        "reliability_bins": [row for row in bins["bins"] if row["count"]],
    }


@dataclass(frozen=True)
class CalibrationSet:
    data: Mapping[str, Any]

    def apply(self, model: Mapping[str, Any], questions: QuestionSet, label_id: str, score: float) -> float | None:
        """None unless model, version, question wording and label all match the fit."""
        if model["digest"] is None or questions.content_sha256 != self.data["questions_sha256"]:
            return None
        fit = self.data["models"].get(f"{model['model']}@{model['digest']}", {}).get(label_id)
        return apply_isotonic(score, fit) if fit else None


def fit_calibration(
    model: Mapping[str, Any],
    questions: QuestionSet,
    scores: Mapping[str, Sequence[float | None]],
    actual: Mapping[str, Sequence[bool]],
    *,
    split_id: str,
) -> tuple[CalibrationSet, dict[str, str]]:
    """Fit each label on its own; too little data gives no calibration instead of a guess."""
    if not split_id.endswith(":dev"):
        raise ValueError("Calibration may only be fitted on a dev split")
    fits, skipped = {}, {}
    for label_id, values in scores.items():
        pairs = [(score, int(true)) for score, true in zip(values, actual[label_id], strict=True) if score is not None]
        positives = sum(true for _, true in pairs)
        if min(positives, len(pairs) - positives) < MINIMUM_PER_CLASS:
            skipped[label_id] = f"needs {MINIMUM_PER_CLASS} examples with and without the label"
            continue
        fit = fit_isotonic([s for s, _ in pairs], [t for _, t in pairs], calibration_split_id=split_id, evaluation_split_id="held-out")
        fits[label_id] = {**fit["parameters"], "sample_count": len(pairs)}
    return CalibrationSet({
        "format": 1, "method": "isotonic_regression", "split_id": split_id, "questions_sha256": questions.content_sha256,
        "models": {f"{model['model']}@{model['digest']}": fits},
    }), skipped


def load_calibration(path: str | Path) -> CalibrationSet:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != 1 or not isinstance(data.get("models"), dict) or not data.get("questions_sha256"):
        raise ValueError("Not a decision calibration file")
    return CalibrationSet(data)


def calibration_hash(calibration: CalibrationSet | None) -> str | None:
    if calibration is None:
        return None
    return hashlib.sha256(json.dumps(calibration.data, sort_keys=True).encode("utf-8")).hexdigest()
