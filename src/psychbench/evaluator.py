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


def _unique_spans(claims: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collect evidence spans once each, so repeated citations earn no extra credit."""
    unique: dict[tuple[Any, ...], dict[str, Any]] = {}
    for claim in claims:
        for span in claim.get("evidence_spans", []):
            unique.setdefault((span.get("text_id"), span.get("start"), span.get("end")), span)
    return list(unique.values())


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def span_metrics(candidate_claims: list[dict[str, Any]], reference_claims: list[dict[str, Any]]) -> dict[str, Any]:
    """Span precision over unique candidate spans and recall over unique reference spans."""
    candidate_spans = _unique_spans(candidate_claims)
    reference_spans = _unique_spans(reference_claims)

    def identical(a: dict[str, Any], b: dict[str, Any]) -> bool:
        return all(a.get(key) == b.get(key) for key in ("text_id", "start", "end"))

    def overlapping(a: dict[str, Any], b: dict[str, Any]) -> bool:
        return span_overlap(a, b) > 0

    def rate(spans: list[dict[str, Any]], others: list[dict[str, Any]], match: Any) -> float:
        return sum(any(match(span, other) for other in others) for span in spans) / len(spans) if spans else 0.0

    precision_exact = rate(candidate_spans, reference_spans, identical)
    recall_exact = rate(reference_spans, candidate_spans, identical)
    precision_relaxed = rate(candidate_spans, reference_spans, overlapping)
    recall_relaxed = rate(reference_spans, candidate_spans, overlapping)
    return {
        "strict_span_precision": precision_exact,
        "strict_span_recall": recall_exact,
        "strict_span_f1": _f1(precision_exact, recall_exact),
        "relaxed_span_precision": precision_relaxed,
        "relaxed_span_recall": recall_relaxed,
        "relaxed_span_f1": _f1(precision_relaxed, recall_relaxed),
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
        "report_version": "score-a-offline-1.1",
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
            "version": "score-a-offline-1.1",
        }).encode("utf-8")).hexdigest(),
    }
    return report


def _pr_auc(
    scored: list[tuple[float, bool]]
) -> float:
    """Average precision (step-wise PR-AUC) for per-claim confidence scores.

    ``scored`` is a list of ``(confidence, is_correct)`` pairs. Claims with tied
    confidence form one threshold, so the result does not depend on their order.
    Returns 0.0 when there are no correct claims.
    """
    total_pos = sum(1 for _, correct in scored if correct)
    if total_pos == 0:
        return 0.0
    ranked = sorted(scored, key=lambda pair: pair[0], reverse=True)
    tp = 0
    previous_recall = 0.0
    auc = 0.0
    for index, (confidence, correct) in enumerate(ranked):
        tp += bool(correct)
        if index + 1 < len(ranked) and ranked[index + 1][0] == confidence:
            continue
        recall = tp / total_pos
        auc += (recall - previous_recall) * tp / (index + 1)
        previous_recall = recall
    return auc
