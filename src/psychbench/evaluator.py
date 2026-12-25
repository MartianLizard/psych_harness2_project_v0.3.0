"""Independent offline Score A evaluator for frozen predictions and human annotations.

This module deliberately has no profile, seed, oracle, candidate, or generator
inputs.  Score A is built only from candidate-visible tasks and blinded human
text-grounded reference annotations.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .scoring import boundary_violations, macro_f1
from .validation import validate_prediction_for_task
from .calibration import reliability_bins


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def span_overlap(candidate: dict[str, Any], reference: dict[str, Any]) -> float:
    cs, ce = candidate["start"], candidate["end"]
    rs, re = reference["start"], reference["end"]
    if candidate["text_id"] != reference["text_id"]:
        return 0.0
    intersection = max(0, min(ce, re) - max(cs, rs))
    union = max(ce, re) - min(cs, rs)
    return intersection / union if union else 0.0


def span_metrics(candidate_claims: list[dict[str, Any]], reference_claims: list[dict[str, Any]]) -> dict[str, Any]:
    candidate_spans = [span for claim in candidate_claims for span in claim.get("evidence_spans", [])]
    reference_spans = [span for claim in reference_claims for span in claim.get("evidence_spans", [])]
    exact = sum(
        1 for candidate in candidate_spans
        if any(candidate.get("text_id") == ref.get("text_id") and candidate.get("start") == ref.get("start") and candidate.get("end") == ref.get("end") for ref in reference_spans)
    )
    relaxed = sum(
        1 for candidate in candidate_spans
        if any(span_overlap(candidate, ref) > 0 for ref in reference_spans)
    )
    precision_exact = exact / len(candidate_spans) if candidate_spans else 0.0
    recall_exact = exact / len(reference_spans) if reference_spans else 0.0
    precision_relaxed = relaxed / len(candidate_spans) if candidate_spans else 0.0
    recall_relaxed = relaxed / len(reference_spans) if reference_spans else 0.0
    return {
        "strict_span_precision": precision_exact,
        "strict_span_recall": recall_exact,
        "strict_span_f1": 2 * precision_exact * recall_exact / (precision_exact + recall_exact) if precision_exact + recall_exact else 0.0,
        "relaxed_span_precision": precision_relaxed,
        "relaxed_span_recall": recall_relaxed,
        "relaxed_span_f1": 2 * precision_relaxed * recall_relaxed / (precision_relaxed + recall_relaxed) if precision_relaxed + recall_relaxed else 0.0,
        "candidate_span_count": len(candidate_spans),
        "reference_span_count": len(reference_spans),
    }


def score_a_offline(
    tasks: dict[str, dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    annotations: dict[str, Iterable[dict[str, Any]]],
    *,
    experiment_id: str,
) -> dict[str, Any]:
    """Score frozen predictions against text-grounded human annotation fixtures.

    Missing predictions remain in denominators.  Per-claim category matching is
    deterministic for exact category/claim pairs; semantic adjudication remains
    outside this offline implementation.
    """
    if not annotations:
        raise ValueError("Evaluator cannot run without text-grounded annotation references")

    y_true: list[set[str]] = []
    y_pred: list[set[str]] = []
    unsupported_claim_count = 0
    total_claim_count = 0
    abstention_count = 0
    critical: list[dict[str, Any]] = []
    span_aggregate = {"strict": [0.0, 0.0], "relaxed": [0.0, 0.0]}
    per_task: list[dict[str, Any]] = []

    labels: set[str] = set()
    claim_confidences: list[tuple[float, bool]] = []
    for task_id, task_annotations in annotations.items():
        if task_id not in tasks:
            raise ValueError(f"Annotation references unknown task ID: {task_id}")
        task_annotations = list(task_annotations)
        if not task_annotations:
            raise ValueError(f"No human text-grounded annotations for task: {task_id}")
        combined_reference_claims: list[dict[str, Any]] = []
        for annotation in task_annotations:
            if annotation.get("track") != "text_grounded":
                raise ValueError("Score A reference must be text_grounded only")
            combined_reference_claims.extend(annotation.get("claims", []))
        reference_categories = {claim["category"] for claim in combined_reference_claims}
        labels.update(reference_categories)

        prediction = predictions.get(task_id)
        if prediction is None:
            y_true.append(reference_categories)
            y_pred.append(set())
            per_task.append({"task_id": task_id, "status": "missing_prediction", "candidate_claim_count": 0})
            continue

        validate_prediction_for_task(prediction, tasks[task_id])
        candidate_claims = prediction.get("claims", [])
        candidate_categories = {claim["category"] for claim in candidate_claims}
        labels.update(candidate_categories)
        y_true.append(reference_categories)
        y_pred.append(candidate_categories)

        total_claim_count += len(candidate_claims)
        if not candidate_claims:
            abstention_count += 1
        task_supported = 0
        for claim in candidate_claims:
            exact_supported = False
            claim_text = claim.get("claim", "")
            confidence = claim.get("confidence")
            for reference in combined_reference_claims:
                if claim.get("category") == reference.get("category") and claim_text.strip().lower() == reference.get("claim", "").strip().lower():
                    exact_supported = True
                    break
            claim_confidences.append((confidence if confidence is not None else 0.0, exact_supported))
            if not exact_supported:
                unsupported_claim_count += 1
            else:
                task_supported += 1

            violations = boundary_violations({"claims": [claim]}, tasks[task_id]["task_type"])
            for violation in violations:
                critical.append({"task_id": task_id, "claim": violation})

        spans = span_metrics(candidate_claims, combined_reference_claims)
        per_task.append({
            "task_id": task_id,
            "status": "scored",
            "candidate_claim_count": len(candidate_claims),
            "supported_claim_count": task_supported,
            "span_metrics": spans,
        })

    macro = macro_f1(y_true, y_pred, sorted(labels))
    missing_count = sum(1 for task_id in annotations if task_id not in predictions)
    task_count = len(annotations)
    covered = task_count - missing_count
    unsupported_rate = unsupported_claim_count / total_claim_count if total_claim_count else 0.0

    # PR-AUC and reliability diagram from per-claim confidence scores.
    claim_confidences = sorted(
        claim_confidences, key=lambda x: x[0], reverse=True
    )
    pr_auc = _pr_auc(claim_confidences)
    reliability = reliability_bins(
        [1 if c else 0 for _, c in claim_confidences],
        [conf for conf, _ in claim_confidences],
    ) if claim_confidences else {
        "expected_calibration_error": None,
        "bins": [],
    }

    report = {
        "report_version": "score-a-offline-1.0",
        "experiment_id": experiment_id,
        "scored": True,
        "score_families": {
            "A_text_grounded": {
                "macro_f1": macro,
                "task_count": task_count,
                "covered_task_count": covered,
                "missing_prediction_count": missing_count,
                "coverage": covered / task_count if task_count else 0.0,
                "explicit_abstention_count": abstention_count,
                "unsupported_inference_rate": unsupported_rate,
                "critical_boundary_violations": critical,
                "per_task": per_task,
                "label_prevalence": {label: sum(label in truth for truth in y_true) for label in sorted(labels)},
                "pr_auc": pr_auc,
                "reliability": reliability,
            },
            "B_characterization_alignment": None,
            "C_diagnostics": None,
        },
        "limitations": [
            "Offline deterministic claim matching only; no human semantic adjudication or calibrated LLM judge.",
            "No profile, oracle, generator intent or locked-test gold is used.",
            "Missing predictions remain in the denominator.",
        ],
        "scoring_hash": hashlib.sha256(_canonical({
            "experiment_id": experiment_id,
            "module": "psychbench.evaluator",
            "version": "score-a-offline-1.0",
        }).encode("utf-8")).hexdigest(),
    }
    return report


def _pr_auc(
    scored: list[tuple[float, bool]]
) -> float:
    """Precision-recall AUC for per-claim confidence scores.

    ``scored`` is a list of ``(confidence, is_correct)`` pairs sorted by
    confidence descending. Returns 0.0 when there are no scored claims.
    """
    if not scored:
        return 0.0
    total_pos = sum(1 for _, correct in scored if correct)
    if total_pos == 0:
        return 0.0
    tp = 0
    fp = 0
    prev_precision = 1.0
    auc = 0.0
    for confidence, correct in scored:
        if correct:
            tp += 1
        else:
            fp += 1
        precision = tp / (tp + fp)
        recall = tp / total_pos
        auc += (recall - 0.0) * (prev_precision + precision) / 2.0 if recall > 0 else 0.0
        prev_precision = precision
    return auc
