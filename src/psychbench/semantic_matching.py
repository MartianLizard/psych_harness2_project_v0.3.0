"""Hybrid deterministic, embedding-assisted and verifier-assisted claim matching."""
from __future__ import annotations

import hashlib
import json
import math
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
    if not math.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
        raise ValueError("cosine similarity threshold must be finite and in [-1,1]")
    predicted_text = [normalized_claim_text(claim) for claim in predicted]
    reference_text = [normalized_claim_text(claim) for claim in reference]
    predicted_vectors = adapter.embed(predicted_text, model_id, model_revision)
    reference_vectors = adapter.embed(reference_text, model_id, model_revision)
    if len(predicted_vectors) != len(predicted) or len(reference_vectors) != len(reference):
        raise ValueError("Embedding adapter must return one vector per input claim")
    if any(not vector for vector in [*predicted_vectors, *reference_vectors]):
        raise ValueError("Embedding adapter returned an empty vector")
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
    """Compute maximum-cardinality, then maximum-weight, one-to-one matching.

    Successive shortest augmenting paths over a unit-capacity residual network
    allow an earlier edge to be rerouted when that increases total matching
    cardinality or weight. ``weights`` optionally overrides pair scores by the
    candidate's status; otherwise a candidate's explicit weight or similarity
    is used.
    """
    if predicted_count < 0 or reference_count < 0 or len(matrix) != predicted_count:
        raise ValueError("Matching matrix dimensions must agree with claim counts")
    candidate_map: dict[tuple[int, int], dict[str, Any]] = {}
    for predicted_index, row in enumerate(matrix):
        for candidate in row:
            reference_index = candidate.get("reference_index")
            similarity = candidate.get("similarity")
            if not isinstance(reference_index, int) or isinstance(reference_index, bool) or not 0 <= reference_index < reference_count:
                raise ValueError("Candidate reference_index is outside matching dimensions")
            score = candidate.get("weight", similarity)
            if weights is not None and candidate.get("status") in weights:
                score = weights[candidate["status"]]
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
                raise ValueError("Candidate matching weight must be a finite number")
            if isinstance(similarity, bool) or not isinstance(similarity, (int, float)) or not math.isfinite(similarity):
                raise ValueError("Candidate similarity must be a finite number")
            pair = (predicted_index, reference_index)
            item = {"similarity": float(similarity), "weight": float(score), "status": candidate.get("status")}
            if pair not in candidate_map or item["weight"] > candidate_map[pair]["weight"]:
                candidate_map[pair] = item

    source = 0
    predicted_offset = 1
    reference_offset = predicted_offset + predicted_count
    sink = reference_offset + reference_count
    graph: list[list[list[Any]]] = [[] for _ in range(sink + 1)]

    def add_edge(start: int, end: int, capacity: int, cost: float, metadata: dict[str, Any] | None = None) -> None:
        forward = [end, capacity, cost, len(graph[end]), metadata]
        reverse = [start, 0, -cost, len(graph[start]), None]
        graph[start].append(forward)
        graph[end].append(reverse)

    for predicted_index in range(predicted_count):
        add_edge(source, predicted_offset + predicted_index, 1, 0.0)
    for (predicted_index, reference_index), item in sorted(candidate_map.items()):
        add_edge(
            predicted_offset + predicted_index,
            reference_offset + reference_index,
            1,
            -item["weight"],
            {"predicted_index": predicted_index, "reference_index": reference_index, **item},
        )
    for reference_index in range(reference_count):
        add_edge(reference_offset + reference_index, sink, 1, 0.0)

    # Augment until no path remains: this maximizes cardinality. The shortest
    # residual path at each cardinality minimizes cost (maximizes weight).
    while True:
        distances = [math.inf] * len(graph)
        previous: list[tuple[int, int] | None] = [None] * len(graph)
        distances[source] = 0.0
        for _ in range(len(graph) - 1):
            changed = False
            for node, edges in enumerate(graph):
                if not math.isfinite(distances[node]):
                    continue
                for edge_index, edge in enumerate(edges):
                    next_node, capacity, cost = edge[0], edge[1], edge[2]
                    proposed = distances[node] + cost
                    if capacity and proposed < distances[next_node]:
                        distances[next_node] = proposed
                        previous[next_node] = (node, edge_index)
                        changed = True
            if not changed:
                break
        if previous[sink] is None:
            break
        node = sink
        while node != source:
            prior_node, edge_index = previous[node]
            edge = graph[prior_node][edge_index]
            edge[1] -= 1
            graph[node][edge[3]][1] += 1
            node = prior_node

    matches = []
    for predicted_index in range(predicted_count):
        for edge in graph[predicted_offset + predicted_index]:
            metadata = edge[4]
            if metadata is not None and edge[1] == 0:
                matches.append(metadata)
    matches.sort(key=lambda item: (item["predicted_index"], item["reference_index"]))
    used_predictions = {item["predicted_index"] for item in matches}
    used_references = {item["reference_index"] for item in matches}
    return {
        "matches": matches,
        "unmatched_predictions": [index for index in range(predicted_count) if index not in used_predictions],
        "unmatched_references": [index for index in range(reference_count) if index not in used_references],
        "algorithm": "successive_shortest_augmenting_path_max_cardinality_max_weight_v1",
    }


def strict_evaluation(predicted: Sequence[dict[str, Any]], reference: Sequence[dict[str, Any]]) -> dict[str, Any]:
    matrix = []
    unresolved = 0
    for predicted_claim in predicted:
        row = []
        for reference_index, reference_claim in enumerate(reference):
            result = deterministic_match(predicted_claim, reference_claim)
            if result["status"] == "equivalent":
                row.append({"reference_index": reference_index, "similarity": 1.0, "weight": 1.0, "status": "equivalent"})
        if len(row) > 1:
            unresolved += 1
        matrix.append(row)
    matching = maximum_weight_matching(matrix, len(predicted), len(reference))
    matched_pairs = [
        {"predicted_index": item["predicted_index"], "reference_index": item["reference_index"], "mode": "strict"}
        for item in matching["matches"]
    ]
    matches = len(matched_pairs)
    precision = matches / len(predicted) if predicted else 0.0
    recall = matches / len(reference) if reference else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matches": matched_pairs,
        "unmatched_predictions": len(matching["unmatched_predictions"]),
        "unmatched_references": len(matching["unmatched_references"]),
        "unresolved_pairs": unresolved,
        "algorithm": matching["algorithm"],
    }


def _opposite_polarity(predicted: dict[str, Any], reference: dict[str, Any]) -> bool:
    return {canonical_claim(predicted)["polarity"], canonical_claim(reference)["polarity"]} == {"positive", "negative"}


def hybrid_evaluation(predicted: Sequence[dict[str, Any]], reference: Sequence[dict[str, Any]], *, threshold: float = 0.75, embedding_adapter: LocalEmbeddingAdapter | None = None, embedding_model_id: str = "local-fixture", embedding_model_revision: str = "1") -> dict[str, Any]:
    strict = strict_evaluation(predicted, reference)
    adapter = embedding_adapter or DeterministicHashEmbeddingAdapter()
    retrieval = embedding_candidate_matrix(predicted, reference, adapter, embedding_model_id, embedding_model_revision, threshold)

    def score(matrix: Sequence[Sequence[dict[str, Any]]]) -> dict[str, Any]:
        matching = maximum_weight_matching(matrix, len(predicted), len(reference))
        count = len(matching["matches"])
        precision = count / len(predicted) if predicted else 0.0
        recall = count / len(reference) if reference else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"precision": precision, "recall": recall, "f1": f1, "bipartite": matching}

    # Embeddings barely separate a claim from its negation, so the hybrid view
    # removes explicitly opposite pairs before matching.
    compatible = [
        [
            candidate for candidate in row
            if not _opposite_polarity(predicted[index], reference[candidate["reference_index"]])
        ]
        for index, row in enumerate(retrieval["matrix"])
    ]
    semantic = score(retrieval["matrix"])
    hybrid = score(compatible)
    return {
        "strict": strict,
        "semantic": {**semantic, "candidate_retrieval": retrieval},
        "hybrid": {
            "precision": hybrid["precision"],
            "recall": hybrid["recall"],
            "f1": hybrid["f1"],
            "matches": hybrid["bipartite"]["matches"],
            "unmatched_predictions": hybrid["bipartite"]["unmatched_predictions"],
            "unmatched_references": hybrid["bipartite"]["unmatched_references"],
            "excluded_opposite_polarity_pairs": retrieval["candidate_count"] - sum(len(row) for row in compatible),
        },
    }
