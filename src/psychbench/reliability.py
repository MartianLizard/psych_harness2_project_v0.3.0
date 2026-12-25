"""Inter-annotator reliability and evidence-span agreement metrics.

This module uses no extra statistical dependencies.  It reports assumptions
and missing-data behavior explicitly rather than inventing universal thresholds.
"""
from __future__ import annotations

from collections import Counter
from math import sqrt
import random
from typing import Iterable, Sequence, Any


def percent_agreement(ratings: Sequence[Sequence[str]]) -> dict[str, Any]:
    if not ratings:
        raise ValueError("ratings cannot be empty")
    width = len(ratings[0])
    if width < 2:
        raise ValueError("at least two annotators are required")
    if any(len(row) != width for row in ratings):
        raise ValueError("ratings must be a rectangular matrix")
    available = 0
    agreements = 0
    per_item = []
    for row in ratings:
        values = [value for value in row if value is not None]
        if len(values) < 2:
            per_item.append(None)
            continue
        pairwise_agreed = sum(a == b for i, a in enumerate(values) for b in values[i+1:])
        pairwise_total = len(values) * (len(values) - 1) / 2
        ratio = pairwise_agreed / pairwise_total if pairwise_total else 1.0
        agreements += pairwise_agreed
        available += pairwise_total
        per_item.append(ratio)
    return {"percent_agreement": agreements / available if available else 0.0, "items": len(ratings), "per_item": per_item}


def cohen_kappa(rater_a: Sequence[str | None], rater_b: Sequence[str | None]) -> dict[str, Any]:
    if len(rater_a) != len(rater_b):
        raise ValueError("raters must have the same number of items")
    pairs = [(a, b) for a, b in zip(rater_a, rater_b) if a is not None and b is not None]
    if not pairs:
        return {"kappa": None, "items": 0, "missing": len(rater_a)}
    categories = sorted({value for pair in pairs for value in pair})
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    counts_a = Counter(a for a, _ in pairs)
    counts_b = Counter(b for _, b in pairs)
    chance = sum((counts_a[c] / n) * (counts_b[c] / n) for c in categories)
    kappa = (observed - chance) / (1 - chance) if 1 - chance else 1.0
    return {"kappa": kappa, "items": n, "missing": len(rater_a) - n, "categories": categories}


def fleiss_kappa(ratings: Sequence[Sequence[str | None]]) -> dict[str, Any]:
    if not ratings:
        raise ValueError("ratings cannot be empty")
    categories = sorted({value for row in ratings for value in row if value is not None})
    n_items = len(ratings)
    n_raters = len(ratings[0])
    if any(len(row) != n_raters for row in ratings):
        raise ValueError("ratings must be rectangular")
    matrix = []
    for row in ratings:
        counts = Counter(value for value in row if value is not None)
        matrix.append([counts[c] for c in categories])
    agree_sum = 0.0
    category_totals = [0 for _ in categories]
    for counts, row in zip(matrix, ratings):
        r = sum(counts)
        if r < 2:
            continue
        agree_sum += (sum(value * value for value in counts) - r) / (r * (r - 1))
        for index, value in enumerate(counts):
            category_totals[index] += value
    total_ratings = sum(category_totals)
    if total_ratings == 0:
        return {"kappa": None, "items": n_items, "annotators": n_raters}
    pi = [value / total_ratings for value in category_totals]
    observed = agree_sum / sum(1 for row in ratings if sum(Counter(value for value in row if value is not None).values()) >= 2)
    chance = sum(value * value for value in pi)
    kappa = (observed - chance) / (1 - chance) if 1 - chance else 1.0
    return {"kappa": kappa, "items": n_items, "annotators": n_raters, "categories": categories}


def span_agreement(candidate: dict[str, Any], reference: dict[str, Any]) -> dict[str, float]:
    if candidate["text_id"] != reference["text_id"]:
        return {"exact": 0.0, "iou": 0.0, "overlap": 0.0, "boundary": 0.0}
    cs, ce = candidate["start"], candidate["end"]
    rs, re = reference["start"], reference["end"]
    intersection = max(0, min(ce, re) - max(cs, rs))
    union = max(ce, re) - min(cs, rs)
    iou = intersection / union if union else 1.0
    exact = 1.0 if cs == rs and ce == re else 0.0
    overlap = intersection / min(ce - cs, re - rs) if ce > cs and re > rs else 0.0
    boundary = 1.0 if cs == rs and ce == re else 0.0
    return {"exact": exact, "iou": iou, "overlap": overlap, "boundary": boundary}


def multilabel_agreement(annotation_a: Iterable[str], annotation_b: Iterable[str]) -> dict[str, float]:
    a, b = set(annotation_a), set(annotation_b)
    labels = sorted(a | b)
    if not labels:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "items": 0.0}
    tp = len(a & b)
    fp = len(a - b)
    fn = len(b - a)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "items": float(len(labels))}


def _nominal_difference(a: str, b: str) -> float:
    return 0.0 if a == b else 1.0


def _ordinal_difference(a: str, b: str, categories: Sequence[str]) -> float:
    if a not in categories or b not in categories:
        raise ValueError("Ordinal rating is outside the declared category order")
    a_index, b_index = categories.index(a), categories.index(b)
    return ((a_index - b_index) ** 2) / ((len(categories) - 1) ** 2) if len(categories) > 1 else 0.0


def krippendorff_alpha(ratings: Sequence[Sequence[str | None]], *, level: str = "nominal", categories: Sequence[str] | None = None) -> dict[str, Any]:
    if level not in {"nominal", "ordinal"}:
        raise ValueError("Krippendorff level must be nominal or ordinal")
    if not ratings:
        raise ValueError("ratings cannot be empty")
    values = sorted({value for row in ratings for value in row if value is not None})
    if categories is None:
        categories = values
    if level == "ordinal" and len(categories) < 2:
        raise ValueError("ordinal Krippendorff alpha requires at least two categories")

    observed = 0.0
    pairs = 0
    for row in ratings:
        values_row = [value for value in row if value is not None]
        for index, a in enumerate(values_row):
            for b in values_row[index + 1:]:
                difference = _nominal_difference(a, b) if level == "nominal" else _ordinal_difference(a, b, categories)
                observed += difference
                pairs += 1
    if pairs == 0:
        return {"alpha": None, "items": len(ratings), "level": level, "pairs": 0}

    flat = [value for row in ratings for value in row if value is not None]
    expected = 0.0
    expected_pairs = 0
    for index, a in enumerate(flat):
        for b in flat[index + 1:]:
            difference = _nominal_difference(a, b) if level == "nominal" else _ordinal_difference(a, b, categories)
            expected += difference
            expected_pairs += 1
    if expected_pairs == 0:
        return {"alpha": 1.0, "items": len(ratings), "level": level, "pairs": pairs}
    observed_mean = observed / pairs
    expected_mean = expected / expected_pairs
    alpha = 1.0 if expected_mean == 0 else 1.0 - observed_mean / expected_mean
    return {"alpha": alpha, "items": len(ratings), "level": level, "pairs": pairs, "categories": list(categories)}


def weighted_cohen_kappa(rater_a: Sequence[str | None], rater_b: Sequence[str | None], categories: Sequence[str]) -> dict[str, Any]:
    if len(rater_a) != len(rater_b):
        raise ValueError("raters must have the same number of items")
    pairs = [(a, b) for a, b in zip(rater_a, rater_b) if a is not None and b is not None]
    if not pairs:
        return {"kappa": None, "items": 0, "missing": len(rater_a), "categories": list(categories)}
    n = len(pairs)
    counts_a = Counter(a for a, _ in pairs)
    counts_b = Counter(b for _, b in pairs)
    observed = sum(_ordinal_difference(a, b, categories) for a, b in pairs) / n
    chance = sum(
        (counts_a[a] / n) * (counts_b[b] / n) * _ordinal_difference(a, b, categories)
        for a in categories for b in categories
    )
    kappa = 1.0 if chance == 0 else 1.0 - observed / chance
    return {"kappa": kappa, "items": n, "missing": len(rater_a) - n, "categories": list(categories)}


def bootstrap_confidence_interval(values: Sequence[float], *, iterations: int = 1000, confidence: float = 0.95, seed: int = 0, statistic: str = "mean") -> dict[str, Any]:
    if not values:
        raise ValueError("bootstrap values cannot be empty")
    if iterations < 100:
        raise ValueError("bootstrap iterations must be at least 100")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be in (0,1)")
    if statistic not in {"mean"}:
        raise ValueError("Only mean bootstrap statistic is implemented")
    rng = random.Random(seed)
    estimates = []
    for _ in range(iterations):
        sample = [rng.choice(values) for _ in values]
        estimates.append(sum(sample) / len(sample))
    estimates.sort()
    lower_index = int((1.0 - confidence) / 2.0 * iterations)
    upper_index = min(iterations - 1, int((1.0 + confidence) / 2.0 * iterations))
    return {
        "estimate": sum(values) / len(values),
        "lower": estimates[lower_index],
        "upper": estimates[upper_index],
        "confidence": confidence,
        "iterations": iterations,
        "seed": seed,
        "resampling_unit": "item",
        "missing_observations": sum(value is None for value in values),
    }


def cluster_bootstrap_confidence_interval(clusters: dict[str, Sequence[float]], *, iterations: int = 1000, confidence: float = 0.95, seed: int = 0) -> dict[str, Any]:
    if not clusters:
        raise ValueError("clusters cannot be empty")
    if iterations < 100:
        raise ValueError("bootstrap iterations must be at least 100")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be in (0,1)")
    rng = random.Random(seed)
    cluster_ids = list(clusters)
    estimates = []
    for _ in range(iterations):
        selected = [rng.choice(cluster_ids) for _ in cluster_ids]
        pooled = [value for cluster_id in selected for value in clusters[cluster_id] if value is not None]
        estimates.append(sum(pooled) / len(pooled) if pooled else None)
    estimates = [estimate for estimate in estimates if estimate is not None]
    if not estimates:
        return {"estimate": None, "lower": None, "upper": None, "confidence": confidence, "iterations": iterations, "seed": seed, "resampling_unit": "cluster", "missing_observations": "not_applicable"}
    estimates.sort()
    lower_index = int((1.0 - confidence) / 2.0 * len(estimates))
    upper_index = min(len(estimates) - 1, int((1.0 + confidence) / 2.0 * len(estimates)))
    all_values = [value for values in clusters.values() for value in values if value is not None]
    return {"estimate": sum(all_values) / len(all_values) if all_values else None, "lower": estimates[lower_index], "upper": estimates[upper_index], "confidence": confidence, "iterations": iterations, "seed": seed, "resampling_unit": "cluster"}
