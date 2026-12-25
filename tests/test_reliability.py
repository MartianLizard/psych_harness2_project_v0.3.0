import pytest

from psychbench.reliability import (
    cohen_kappa,
    fleiss_kappa,
    multilabel_agreement,
    percent_agreement,
    span_agreement,
    krippendorff_alpha,
    weighted_cohen_kappa,
    bootstrap_confidence_interval,
    cluster_bootstrap_confidence_interval,
)


def test_cohen_kappa_perfect_agreement():
    result = cohen_kappa(["yes", "yes", "no", "no"], ["yes", "yes", "no", "no"])
    assert result["kappa"] == 1.0
    assert result["items"] == 4


def test_cohen_kappa_missing_data_is_reported():
    result = cohen_kappa(["yes", None, "no"], ["yes", "no", None])
    assert result["items"] == 1
    assert result["missing"] == 2


def test_fleiss_kappa_accepts_multiple_raters():
    ratings = [["yes", "yes", "yes"], ["no", "no", "no"], ["yes", "yes", None]]
    result = fleiss_kappa(ratings)
    assert result["annotators"] == 3
    assert result["items"] == 3
    assert result["kappa"] is not None


def test_span_agreement_exact_and_overlap():
    exact = span_agreement({"text_id": "text-1", "start": 2, "end": 6}, {"text_id": "text-1", "start": 2, "end": 6})
    assert exact["exact"] == 1.0
    assert exact["iou"] == 1.0
    partial = span_agreement({"text_id": "text-1", "start": 2, "end": 6}, {"text_id": "text-1", "start": 4, "end": 8})
    assert 0 < partial["iou"] < 1


def test_multilabel_agreement_known_values():
    result = multilabel_agreement(["fear", "sad"], ["fear", "angry"])
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["f1"] == 0.5


def test_nominal_and_ordinal_krippendorff_perfect_agreement():
    ratings = [["yes", "yes", "yes"], ["no", "no", "no"]]
    nominal = krippendorff_alpha(ratings, level="nominal")
    ordinal = krippendorff_alpha(ratings, level="ordinal", categories=["no", "yes"])
    assert nominal["alpha"] == 1.0
    assert ordinal["alpha"] == 1.0


def test_weighted_cohen_kappa_distance_penalty():
    result = weighted_cohen_kappa(["low", "medium", "high"], ["low", "high", "high"], ["low", "medium", "high"])
    assert result["kappa"] is not None


def test_item_and_cluster_bootstrap_are_reproducible():
    item = bootstrap_confidence_interval([0.2, 0.4, 0.6, 0.8], iterations=500, seed=42)
    item_again = bootstrap_confidence_interval([0.2, 0.4, 0.6, 0.8], iterations=500, seed=42)
    assert item == item_again
    cluster = cluster_bootstrap_confidence_interval({"person-a": [0.2, 0.3], "person-b": [0.7, 0.8]}, iterations=500, seed=42)
    assert cluster["resampling_unit"] == "cluster"


def test_percent_agreement_rejects_misaligned_matrix():
    with pytest.raises(ValueError, match="rectangular"):
        percent_agreement([["yes", "yes"], ["no"]])
