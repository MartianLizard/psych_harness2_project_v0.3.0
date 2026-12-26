"""Full annotation-pipeline evaluation primitives.

All matching rules are explicit and deterministic.  Machine, human and
adjudicated references remain separate input sets.
"""
from __future__ import annotations

from typing import Iterable, Any

from .evaluator import _unique_spans, span_metrics


def claim_precision_recall(predicted: Iterable[dict[str, Any]], reference: Iterable[dict[str, Any]]) -> dict[str, float]:
    predicted = list(predicted)
    reference = list(reference)
    predicted_keys = {claim_key(claim) for claim in predicted}
    reference_keys = {claim_key(claim) for claim in reference}
    tp = len(predicted_keys & reference_keys)
    fp = len(predicted_keys - reference_keys)
    fn = len(reference_keys - predicted_keys)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "duplicates": max(0, len(predicted) - len(predicted_keys)), "missed_claim_count": fn, "unsupported_claim_count": fp}


def claim_key(claim: dict[str, Any]) -> tuple[Any, ...]:
    return (
        claim.get("category"),
        claim.get("claim", "").strip().lower(),
        claim.get("claim_type"),
    )


def span_iou(candidate: dict[str, Any], reference: dict[str, Any]) -> float:
    if candidate["text_id"] != reference["text_id"]:
        return 0.0
    cs, ce = candidate["start"], candidate["end"]
    rs, re = reference["start"], reference["end"]
    intersection = max(0, min(ce, re) - max(cs, rs))
    union = max(ce, re) - min(cs, rs)
    return intersection / union if union else 1.0


def evidence_metrics(predicted_claims: Iterable[dict[str, Any]], reference_claims: Iterable[dict[str, Any]]) -> dict[str, float]:
    predicted_claims, reference_claims = list(predicted_claims), list(reference_claims)
    predicted_spans = _unique_spans(predicted_claims)
    reference_spans = _unique_spans(reference_claims)
    metrics = span_metrics(predicted_claims, reference_claims)
    matched_overlap = sum(1 for candidate in predicted_spans if any(span_iou(candidate, ref) > 0 for ref in reference_spans))
    ious = [max((span_iou(candidate, ref) for ref in reference_spans), default=0.0) for candidate in predicted_spans]
    return {
        "exact_precision": metrics["strict_span_precision"],
        "exact_recall": metrics["strict_span_recall"],
        "exact_f1": metrics["strict_span_f1"],
        "overlap_precision": metrics["relaxed_span_precision"],
        "overlap_recall": metrics["relaxed_span_recall"],
        "mean_max_iou": sum(ious) / len(ious) if ious else 0.0,
        "unsupported_evidence_count": len(predicted_spans) - matched_overlap,
    }


def attribution_accuracy(predicted: Iterable[dict[str, Any]], reference: Iterable[dict[str, Any]]) -> dict[str, Any]:
    predicted_by_key = {claim_key(claim): claim for claim in predicted}
    reference_by_key = {claim_key(claim): claim for claim in reference}
    matched = set(predicted_by_key) & set(reference_by_key)
    correct = 0
    errors: dict[str, int] = {"speaker_error": 0, "target_error": 0, "quotation_error": 0, "missing_attribution": 0}
    for key in matched:
        candidate = predicted_by_key[key]
        truth = reference_by_key[key]
        candidate_attr = candidate.get("attribution", {})
        truth_attr = truth.get("attribution", {})
        candidate_speaker = candidate.get("speaker", candidate_attr.get("speaker"))
        truth_speaker = truth.get("speaker", truth_attr.get("speaker"))
        candidate_target = candidate.get("target", candidate_attr.get("target"))
        truth_target = truth.get("target", truth_attr.get("target"))
        if candidate_speaker is None or truth_speaker is None:
            if candidate_speaker != truth_speaker:
                errors["missing_attribution"] += 1
        elif candidate_speaker != truth_speaker:
            errors["speaker_error"] += 1
        if candidate_target != truth_target:
            if candidate_target is None or truth_target is None:
                errors["missing_attribution"] += 1
            else:
                errors["target_error"] += 1
        candidate_modality = candidate.get("modality")
        truth_modality = truth.get("modality")
        if candidate_modality != truth_modality:
            if candidate_modality in {"quoted", "reported"} or truth_modality in {"quoted", "reported"}:
                errors["quotation_error"] += 1
        if candidate_speaker == truth_speaker and candidate_target == truth_target and candidate_modality == truth_modality:
            correct += 1
    total = len(matched)
    return {"accuracy": correct / total if total else 0.0, "items": total, "errors": errors}


def _is_negated(claim: dict[str, Any]) -> bool:
    """Negation is recorded in ``polarity`` by predictions and in ``modality`` by older records."""
    return claim.get("polarity") == "negative" or claim.get("modality") in {"negative", "negated"}


def negation_and_temporal_accuracy(predicted: Iterable[dict[str, Any]], reference: Iterable[dict[str, Any]]) -> dict[str, Any]:
    predicted = list(predicted)
    reference = list(reference)
    predicted_by_key = {claim_key(claim): claim for claim in predicted}
    reference_by_key = {claim_key(claim): claim for claim in reference}
    matched = set(predicted_by_key) & set(reference_by_key)
    negation_correct = 0
    temporal_correct = 0
    negation_items = 0
    temporal_items = 0
    negation_errors: dict[str, int] = {"affirmative_as_negated": 0, "negated_as_affirmative": 0}
    temporal_errors: dict[str, int] = {"current_past": 0, "past_future": 0, "scope_error": 0}
    for key in matched:
        candidate = predicted_by_key[key]
        truth = reference_by_key[key]
        candidate_negated = _is_negated(candidate)
        truth_negated = _is_negated(truth)
        if truth_negated or candidate_negated:
            negation_items += 1
            if candidate_negated == truth_negated:
                negation_correct += 1
            elif candidate_negated:
                negation_errors["affirmative_as_negated"] += 1
            else:
                negation_errors["negated_as_affirmative"] += 1
        candidate_time = candidate.get("temporal_scope")
        truth_time = truth.get("temporal_scope")
        if candidate_time is not None or truth_time is not None:
            temporal_items += 1
            if candidate_time == truth_time:
                temporal_correct += 1
            elif {candidate_time, truth_time} == {"current_event", "retrospective"}:
                temporal_errors["current_past"] += 1
            elif {candidate_time, truth_time} == {"retrospective", "future_oriented"}:
                temporal_errors["past_future"] += 1
            else:
                temporal_errors["scope_error"] += 1
    return {
        "negation_accuracy": negation_correct / negation_items if negation_items else None,
        "negation_items": negation_items,
        "negation_errors": negation_errors,
        "temporal_accuracy": temporal_correct / temporal_items if temporal_items else None,
        "temporal_items": temporal_items,
        "temporal_errors": temporal_errors,
    }


def full_pipeline_report(predicted: Iterable[dict[str, Any]], human_reference: Iterable[dict[str, Any]], adjudicated_reference: Iterable[dict[str, Any]] | None = None) -> dict[str, Any]:
    predicted = list(predicted)
    human = list(human_reference)
    adjudicated = list(adjudicated_reference or [])
    if not human:
        raise ValueError("Full pipeline evaluation requires human reference annotations")
    return {
        "claim_extraction": claim_precision_recall(predicted, human),
        "evidence": evidence_metrics(predicted, human),
        "attribution": attribution_accuracy(predicted, human),
        "negation_temporal": negation_and_temporal_accuracy(predicted, human),
        "source_separation": {
            "machine_result_count": len(predicted),
            "human_reference_count": len(human),
            "adjudicated_reference_count": len(adjudicated),
            "adjudicated_is_not_human_reference": len(adjudicated) == 0 or adjudicated != human,
        },
    }
