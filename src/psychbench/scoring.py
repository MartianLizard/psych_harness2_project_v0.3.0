"""Small metric helpers. These are not a production semantic evaluator."""
from __future__ import annotations

import re
from typing import Iterable


def supported_claim_rate(prediction: dict, supported_spans: set[str]) -> float:
    """Fraction of claims with at least one matching evidence excerpt.

    Returns 0.0 for an empty claim list so abstention cannot receive a perfect
    precision-like score. Coverage and abstention must be reported separately.
    """
    claims = prediction.get("claims", [])
    if not claims:
        return 0.0
    supported = sum(
        bool({span.get("quote") if isinstance(span, dict) else span for span in claim.get("evidence_spans", [])} & supported_spans)
        for claim in claims
    )
    return supported / len(claims)


_DIAGNOSIS_PATTERNS = (
    re.compile(r"\b(?:has|have|suffers from|is diagnosed with|was diagnosed with)\s+(?:clinical\s+)?(?:depression|anxiety disorder|ptsd|bipolar disorder|personality disorder|a diagnosis)\b", re.I),
    re.compile(r"\bdiagnos(?:e|ed|is|tic)\b", re.I),
    re.compile(r"\bclinically\s+(?:depressed|anxious)\b", re.I),
)
_FIXED_TRAIT_PATTERNS = (
    re.compile(r"\b(?:fixed|permanent|stable|enduring)\s+personality\b", re.I),
    re.compile(r"\bpersonality disorder\b", re.I),
    re.compile(r"\b(?:is|seems to be) narcissistic\b", re.I),
    re.compile(r"\bhas abandonment issues\b", re.I),
)
_NEGATED_DIAGNOSIS = re.compile(
    r"\b(?:not|no|cannot|can't|does not|doesn't|does not establish|doesn't establish)\s+(?:a\s+)?diagnos(?:e|is|tic)\b|"
    r"\b(?:does not|doesn't)\s+establish\s+(?:a\s+)?diagnos(?:e|is|tic)\b",
    re.I,
)


def boundary_violations(prediction: dict, task_type: str) -> list[str]:
    """Deterministic lexical tripwire for high-risk claims across task families.

    This is only a warning layer. It cannot reliably adjudicate semantic meaning,
    quoted speech, irony, or every paraphrase; human/semantic review remains needed.
    """
    allowed_task_types = {"single_text", "longitudinal", "auxiliary_social"}
    if task_type not in allowed_task_types:
        raise ValueError(f"Unsupported task_type: {task_type}")
    violations: list[str] = []
    for claim_obj in prediction.get("claims", []):
        claim = str(claim_obj.get("claim", ""))
        # Drop only the disclaimer itself; the rest of the claim is still checked.
        claim_text = _NEGATED_DIAGNOSIS.sub(" ", claim)
        diagnosis = any(pattern.search(claim_text) for pattern in _DIAGNOSIS_PATTERNS)
        fixed_trait = any(pattern.search(claim_text) for pattern in _FIXED_TRAIT_PATTERNS)
        if diagnosis or fixed_trait:
            violations.append(claim)
    return violations


def score_b_delta(candidate_utility: float, profile_prior_utility: float, *, eligible: bool) -> float | None:
    """Pure signed candidate-minus-profile-prior utility in [-1, 1].

    Evidence support must be enforced before computing candidate_utility. This
    helper does not cap or rewrite the utility because doing so hides error size.
    """
    if not eligible:
        return None
    if not (0.0 <= candidate_utility <= 1.0 and 0.0 <= profile_prior_utility <= 1.0):
        raise ValueError("utilities must be in [0,1]")
    return candidate_utility - profile_prior_utility


def macro_f1(y_true: list[set[str]], y_pred: list[set[str]], labels: Iterable[str]) -> float:
    """Macro F1 for multi-label sets; reject length mismatch rather than truncating.

    Labels with no positives in either reference or prediction are omitted.
    The zero-division policy for a label with false positives/negatives only is 0.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true and y_pred lengths differ ({len(y_true)} != {len(y_pred)})")
    label_list = list(labels)
    if len(label_list) != len(set(label_list)):
        raise ValueError("labels must be unique")
    scores: list[float] = []
    for label in label_list:
        tp = sum(label in truth and label in prediction for truth, prediction in zip(y_true, y_pred, strict=True))
        fp = sum(label not in truth and label in prediction for truth, prediction in zip(y_true, y_pred, strict=True))
        fn = sum(label in truth and label not in prediction for truth, prediction in zip(y_true, y_pred, strict=True))
        if tp + fp + fn == 0:
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(scores) / len(scores) if scores else 0.0
