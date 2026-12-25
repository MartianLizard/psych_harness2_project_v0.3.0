from psychbench.semantic_matching import (
    DeterministicHashEmbeddingAdapter,
    canonical_claim,
    deterministic_match,
    hybrid_evaluation,
    strict_evaluation,
    maximum_weight_matching,
)


def _claim(text, polarity="positive", modality="asserted", speaker="speaker", temporal="current_event"):
    return {"category": "expressed_affect", "claim": text, "claim_type": "explicit", "polarity": polarity, "modality": modality, "speaker": speaker, "temporal_scope": temporal}


def test_deterministic_match_rejects_explicit_negation_contradiction():
    positive = _claim("The person avoids social situations.", polarity="positive")
    negative = _claim("The person does not avoid social situations.", polarity="negative", modality="negative")
    assert deterministic_match(positive, negative)["contradiction"] is True
    assert deterministic_match(positive, negative)["status"] == "contradictory"


def test_deterministic_exact_match_is_strict_and_reproducible():
    a = _claim("I feel worried today.")
    b = _claim("I feel worried today.")
    assert deterministic_match(a, b)["status"] == "equivalent"
    report = strict_evaluation([a], [b])
    assert report["precision"] == 1.0
    assert report["recall"] == 1.0


def test_hybrid_report_keeps_strict_semantic_and_hybrid_separate():
    predicted = [_claim("I feel worried today."), _claim("I am calm." )]
    reference = [_claim("I feel worried today."), _claim("I am calm.")]
    report = hybrid_evaluation(predicted, reference, threshold=0.0, embedding_adapter=DeterministicHashEmbeddingAdapter())
    assert report["strict"]["f1"] == 1.0
    assert set(report["semantic"]) >= {"precision", "recall", "f1", "candidate_retrieval", "bipartite"}
    assert set(report["hybrid"]) >= {"precision", "recall", "f1", "matches"}


def test_structured_claim_preserves_polarity_subject_and_temporal_scope():
    claim = canonical_claim(_claim("I feel worried", "positive", "uncertain", "speaker", "retrospective"))
    assert claim["subject"] == "speaker"
    assert claim["polarity"] == "positive"
    assert claim["modality"] == "uncertain"
    assert claim["temporal_scope"] == "retrospective"


def test_maximum_weight_matching_reroutes_to_preserve_cardinality():
    result = maximum_weight_matching([
        [{"reference_index": 0, "similarity": 0.9}, {"reference_index": 1, "similarity": 0.8}],
        [{"reference_index": 0, "similarity": 0.85}],
    ], predicted_count=2, reference_count=2)
    assert {(item["predicted_index"], item["reference_index"]) for item in result["matches"]} == {(0, 1), (1, 0)}
    assert result["unmatched_predictions"] == []
    assert result["unmatched_references"] == []


def test_strict_evaluation_enforces_one_to_one_counts():
    duplicate = _claim("I feel worried today.")
    result = strict_evaluation([duplicate, duplicate], [duplicate])
    assert result["precision"] == 0.5
    assert result["recall"] == 1.0
    assert result["unmatched_references"] == 0
    assert result["unmatched_predictions"] == 1
