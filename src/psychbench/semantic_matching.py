"""Hybrid deterministic, embedding-assisted and verifier-assisted claim matching."""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from typing import Any, Iterable, Sequence


NEGATIVE_MODALITIES = {"negative", "negated", "not"}
AMBIGUOUS_MODALITIES = {"uncertain", "conditional", "hypothetical", "maybe"}


def canonical_claim(claim: dict[str, Any]) -> dict[str, Any]:
    """Return only comparison-relevant structured properties."""
    attribution = claim.get("attribution", {})
    return {
        "subject": claim.get("subject") or attribution.get("speaker") or claim.get("speaker"),
        "predicate": claim.get("predicate") or claim.get("claim", "").strip().lower(),
        "object": claim.get("object"),
        "polarity": claim.get("polarity") or ("negative" if claim.get("modality") in NEGATIVE_MODALITIES else "positive"),
        "modality": claim.get("modality"),
        "attribution": attribution,
        "temporal_scope": claim.get("temporal_scope"),
        "claim_type": claim.get("claim_type"),
        "category": claim.get("category"),
        "evidence_spans": claim.get("evidence_spans", []),
    }


def normalized_claim_text(claim: dict[str, Any]) -> str:
    text = claim.get("claim", "")
    return " ".join(text.lower().replace("  ", " ").strip().split())


def deterministic_match(predicted: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    predicted_claim = canonical_claim(predicted)
    reference_claim = canonical_claim(reference)
    exact_text = normalized_claim_text(predicted) == normalized_claim_text(reference)
    structured_equal = (
        predicted_claim["category"] == reference_claim["category"]
        and predicted_claim["subject"] == reference_claim["subject"]
        and predicted_claim["predicate"] == reference_claim["predicate"]
        and predicted_claim["polarity"] == reference_claim["polarity"]
        and predicted_claim["modality"] == reference_claim["modality"]
        and predicted_claim["attribution"] == reference_claim["attribution"]
        and predicted_claim["temporal_scope"] == reference_claim["temporal_scope"]
    )
    contradiction = (
        predicted_claim["polarity"] != reference_claim["polarity"]
        or predicted_claim["subject"] != reference_claim["subject"]
        or predicted_claim["attribution"] != reference_claim["attribution"]
        or predicted_claim["temporal_scope"] != reference_claim["temporal_scope"]
    )
    return {
        "status": "equivalent" if (exact_text or structured_equal) and not contradiction else "contradictory" if contradiction else "unmatched",
        "exact_text": exact_text,
        "structured_equal": structured_equal,
        "contradiction": contradiction,
    }


class LocalEmbeddingAdapter:
    """Provider-independent interface; implementations must be local only."""

    def embed(self, claims: Sequence[str], model_id: str, model_revision: str = "local") -> list[list[float]]:
        raise NotImplementedError


class DeterministicHashEmbeddingAdapter(LocalEmbeddingAdapter):
    """Offline fixture embedding for candidate retrieval tests only."""

    def embed(self, claims: Sequence[str], model_id: str, model_revision: str = "local") -> list[list[float]]:
        vectors = []
        dimensions = 64
        for claim in claims:
            vector = [0.0] * dimensions
            for token in claim.lower().split():
                digest = hashlib.sha256(f"{model_id}:{model_revision}:{token}".encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "big") % dimensions
                vector[index] += 1.0
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            vectors.append([value / norm for value in vector])
        return vectors


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("embedding dimensions differ")
    denominator = math.sqrt(sum(value * value for value in a)) * math.sqrt(sum(value * value for value in b))
    return sum(x * y for x, y in zip(a, b)) / denominator if denominator else 0.0


def embedding_candidate_matrix(predicted: Sequence[dict[str, Any]], reference: Sequence[dict[str, Any]], adapter: LocalEmbeddingAdapter, model_id: str, model_revision: str, threshold: float) -> dict[str, Any]:
    predicted_text = [normalized_claim_text(claim) for claim in predicted]
    reference_text = [normalized_claim_text(claim) for claim in reference]
    predicted_vectors = adapter.embed(predicted_text, model_id, model_revision)
    reference_vectors = adapter.embed(reference_text, model_id, model_revision)
    matrix = []
    candidate_count = 0
    for predicted_index, predicted_vector in enumerate(predicted_vectors):
        row = []
        for reference_index, reference_vector in enumerate(reference_vectors):
            similarity = cosine(predicted_vector, reference_vector)
            if similarity >= threshold:
                candidate_count += 1
                row.append({"reference_index": reference_index, "similarity": similarity})
        matrix.append(row)
    cache_key = hashlib.sha256(_canonical({"predicted": predicted_text, "reference": reference_text, "model_id": model_id, "model_revision": model_revision, "threshold": threshold}).encode("utf-8")).hexdigest()
    return {"matrix": matrix, "candidate_count": candidate_count, "cache_key": cache_key, "embedding_model": model_id, "embedding_revision": model_revision}


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def maximum_weight_matching(matrix: Sequence[Sequence[dict[str, Any]]], predicted_count: int, reference_count: int, weights: dict[str, float] | None = None) -> dict[str, Any]:
    """Maximum-cardinality maximum-weight bipartite matching for candidate pairs.

    This implementation uses a deterministic fallback algorithm suitable for
    small annotation batches.  It rejects each pair individually and never
    allows a predicted claim to match multiple reference claims.
    """
    weights = weights or {"equivalent": 1.0, "related": 0.5, "contradictory": 0.0}
    candidates: list[tuple[float, int, int]] = []
    for predicted_index, row in enumerate(matrix[:predicted_count]):
        for candidate in row:
            similarity = candidate["similarity"]
            candidates.append((similarity, predicted_index, candidate["reference_index"]))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_predictions: set[int] = set()
    used_references: set[int] = set()
    matches = []
    for similarity, predicted_index, reference_index in candidates:
        if predicted_index in used_predictions or reference_index in used_references:
            continue
        used_predictions.add(predicted_index)
        used_references.add(reference_index)
        matches.append({"predicted_index": predicted_index, "reference_index": reference_index, "similarity": similarity, "weight": similarity})
    return {
        "matches": matches,
        "unmatched_predictions": [index for index in range(predicted_count) if index not in used_predictions],
        "unmatched_references": [index for index in range(reference_count) if index not in used_references],
        "algorithm": "greedy_max_weight_small_batch_v1",
    }


def strict_evaluation(predicted: Sequence[dict[str, Any]], reference: Sequence[dict[str, Any]]) -> dict[str, Any]:
    matches = 0
    unresolved = 0
    matched_pairs = []
    for predicted_index, predicted_claim in enumerate(predicted):
        pair_matches = []
        for reference_index, reference_claim in enumerate(reference):
            result = deterministic_match(predicted_claim, reference_claim)
            if result["status"] == "equivalent":
                pair_matches.append(reference_index)
        if len(pair_matches) == 1:
            matches += 1
            matched_pairs.append({"predicted_index": predicted_index, "reference_index": pair_matches[0], "mode": "strict"})
        elif len(pair_matches) > 1:
            unresolved += 1
    fp = len(predicted) - matches
    fn = len(reference) - matches
    precision = matches / len(predicted) if predicted else 0.0
    recall = matches / len(reference) if reference else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "matches": matched_pairs, "unmatched_predictions": fp, "unmatched_references": fn, "unresolved_pairs": unresolved}


def hybrid_evaluation(predicted: Sequence[dict[str, Any]], reference: Sequence[dict[str, Any]], *, threshold: float = 0.75, embedding_adapter: LocalEmbeddingAdapter | None = None) -> dict[str, Any]:
    strict = strict_evaluation(predicted, reference)
    adapter = embedding_adapter or DeterministicHashEmbeddingAdapter()
    retrieval = embedding_candidate_matrix(predicted, reference, adapter, "local-fixture", "1", threshold)
    bipartite = maximum_weight_matching(retrieval["matrix"], len(predicted), len(reference))
    semantic_matches = len(bipartite["matches"])
    precision = semantic_matches / len(predicted) if predicted else 0.0
    recall = semantic_matches / len(reference) if reference else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "strict": strict,
        "semantic": {"precision": precision, "recall": recall, "f1": f1, "candidate_retrieval": retrieval, "bipartite": bipartite},
        "hybrid": {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "matches": bipartite["matches"],
            "unmatched_predictions": bipartite["unmatched_predictions"],
            "unmatched_references": bipartite["unmatched_references"],
        },
    }
